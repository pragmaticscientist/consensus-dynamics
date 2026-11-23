"""Shared contracts for the versioned open-weight comparison cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .experiment_config import ServingConfig
from .vllm_model_registry import MODEL_KEYS, VLLM_MODEL_SPECS
from .nemotron_thinking_compat import (
    EXECUTION_PROFILE as NEMOTRON_THINKING_COMPAT_EXECUTION_PROFILE,
    MODEL_KEYS as NEMOTRON_THINKING_COMPAT_MODEL_KEYS,
    SOURCE_FILES as NEMOTRON_THINKING_COMPAT_FILES,
    WORKER_CLASS as NEMOTRON_THINKING_WORKER_CLASS,
)
from .nemotron_thinking_eos_guard import (
    EXECUTION_PROFILE as NEMOTRON_THINKING_EOS_GUARD_EXECUTION_PROFILE,
    SOURCE_FILES as NEMOTRON_THINKING_EOS_GUARD_FILES,
    WORKER_CLASS as NEMOTRON_THINKING_EOS_GUARD_WORKER_CLASS,
)
from .nemotron_thinking_handoff import (
    EXECUTION_PROFILE as NEMOTRON_SUPER_HANDOFF_EXECUTION_PROFILE,
    MODEL_KEY as NEMOTRON_SUPER_HANDOFF_MODEL_KEY,
    SOURCE_FILES as NEMOTRON_SUPER_HANDOFF_FILES,
    STRUCTURED_MANAGER_SOURCE_SHA256 as NEMOTRON_SUPER_HANDOFF_MANAGER_SOURCES,
)


OPEN_WEIGHT_COMPARISON_CAMPAIGN_DESIGN = "open_weight_comparison_50_v1"
OPEN_WEIGHT_V3_COMPARISON_CAMPAIGN_DESIGN = "open_weight_v3_comparison_50_v1"
OPEN_WEIGHT_V3_COMPARISON_CAMPAIGN_TAG = "v3-frozen-50-h100-20260926-r1"
OPEN_WEIGHT_V4_COMPARISON_CAMPAIGN_DESIGN = "open_weight_v4_comparison_50_v1"
OPEN_WEIGHT_V4_COMPARISON_CAMPAIGN_TAG = "v4-frozen-50-h100-r1"
OPEN_WEIGHT_V5_COMPARISON_CAMPAIGN_DESIGN = "open_weight_v5_comparison_50_v1"
OPEN_WEIGHT_V5_COMPARISON_CAMPAIGN_TAG = "v5-frozen-50-h100-r1"
OPEN_WEIGHT_V2_ABLATION_CAMPAIGN_DESIGN = "open_weight_v2_ablation_50_v1"
OPEN_WEIGHT_V2_ABLATION_CAMPAIGN_TAG = "v2-ablation-50-h100-r1"
OPEN_WEIGHT_COMPARISON_CAMPAIGN_TAG = (
    "open-weight-v2-comparison-50-fixed-horizon-v1"
)
OPEN_WEIGHT_COMPARISON_SERVING_PROFILE = "open_weight_comparison_h100_compiled_v1"
OPEN_WEIGHT_COMPARISON_PROTOCOL_VARIANT = "open_weight_comparison_50_v1"
OPEN_WEIGHT_COMPARISON_PROMPT_VERSION = "v2"
OPEN_WEIGHT_COMPARISON_NUM_ROUNDS = 15
OPEN_WEIGHT_COMPARISON_POST_CONSENSUS_ROUNDS = None
OPEN_WEIGHT_COMPARISON_SUPPORT_LEVELS = (5, 4, 3, 2, 1)
OPEN_WEIGHT_COMPARISON_REPLICATES = 10
OPEN_WEIGHT_COMPARISON_SEEDS = (
    2498353670166955377,
    6846838996429878963,
    8129244697074781889,
    6439609146822317169,
    6728883460948605123,
    2395398345418860991,
    7200058058000281276,
    298016318659094249,
    8842976304262788939,
    152567206013833611,
)
OPEN_WEIGHT_COMPARISON_SAMPLING_MODE = "model_recommended"
OPEN_WEIGHT_COMPARISON_PREFIX_CACHE_MODE = "enabled"
OPEN_WEIGHT_COMPARISON_ACTIVATION_CAPTURE_PROFILE = "none"
OPEN_WEIGHT_COMPARISON_EXECUTION_MODE = "compiled"
OPEN_WEIGHT_COMPARISON_MAX_PARALLEL_GAMES = 2
OPEN_WEIGHT_COMPARISON_MAX_NUM_SEQS = 10
OPEN_WEIGHT_COMPARISON_DTYPE = "bfloat16"
OPEN_WEIGHT_COMPARISON_GPU_TYPE = "h100"
OPEN_WEIGHT_COMPARISON_CUDA_MODULE = "cuda/13.0"
OPEN_WEIGHT_COMPARISON_VLLM_VERSION = "0.26.0"
OPEN_WEIGHT_COMPARISON_THINKING_TOKEN_BUDGET = 2048
NEMOTRON_FORCE_NONEMPTY_CONTENT_EXECUTION_PROFILE = (
    "nemotron_thinking_history_force_nonempty_content_2048_v1"
)
NEMOTRON_TEXT_BOUNDARY_COMPAT_EXECUTION_PROFILE = (
    "nemotron_text_boundary_compat_force_nonempty_content_2048_v1"
)
NEMOTRON_SUPER_STRUCTURED_OUTPUT_EXECUTION_PROFILE = (
    "nemotron_super_structured_output_in_reasoning_force_nonempty_content_2048_v1"
)
NEMOTRON_TEXT_BOUNDARY_COMPAT_MODEL_KEYS = frozenset(
    {"nemotron-nano-9b-v2", "nemotron-super-49b-v1-5-fp8"}
)
NEMOTRON_SUPER_STRUCTURED_OUTPUT_MODEL_KEYS = frozenset(
    {"nemotron-super-49b-v1-5-fp8"}
)
NEMOTRON_TEXT_BOUNDARY_COMPAT_FILES = (
    "vllm/nemotron_v3_reasoning_end_compat.py",
    "consensus_dynamics/nemotron_reasoning_compat.py",
)
OPEN_WEIGHT_COMPARISON_MODEL_KEYS = (
    "gemma4-31b", "qwen3.5-4b", "qwen3.6-27b", "llama3.1-70b",
    "qwen3.6-35b-a3b", "gpt-oss-120b", "qwen3.8-27b", "gemma2-27b",
    "qwen2.5-32b", "llama3.3-70b", "gemma3-27b", "gpt-oss-20b",
    "qwen3-vl-32b", "qwen3.5-27b", "gemma2-9b", "llama3.1-8b",
    "qwen2.5-7b", "qwen3-8b", "qwen3-vl-8b", "gemma4-e4b",
)
NVIDIA_EXTENSION_MODEL_KEYS = (
    "nemotron-nano-9b-v2",
    "nemotron-super-49b-v1-5-fp8",
    "nemotron-cascade-2-30b-a3b",
)
OPEN_WEIGHT_V3_COMPARISON_EXCLUDED_MODEL_KEYS = frozenset(
    {"qwen3.5-4b", "gemma4-e4b"}
)
OPEN_WEIGHT_V3_COMPARISON_MODEL_KEYS = tuple(
    key
    for key in OPEN_WEIGHT_COMPARISON_MODEL_KEYS
    if key not in OPEN_WEIGHT_V3_COMPARISON_EXCLUDED_MODEL_KEYS
) + NVIDIA_EXTENSION_MODEL_KEYS
OPEN_WEIGHT_V4_COMPARISON_MODEL_KEYS = OPEN_WEIGHT_V3_COMPARISON_MODEL_KEYS
OPEN_WEIGHT_V5_COMPARISON_MODEL_KEYS = OPEN_WEIGHT_V4_COMPARISON_MODEL_KEYS
OPEN_WEIGHT_V2_ABLATION_MODEL_KEYS = OPEN_WEIGHT_V3_COMPARISON_MODEL_KEYS

# These are compatibility profiles, not scientific treatments. All models
# still use the same v2 prompts, schedule, sampling mode, and game mechanics.
OPEN_WEIGHT_COMPARISON_EXECUTION_PROFILE_BY_MODEL_KEY = {
    **{key: "standard" for key in MODEL_KEYS},
    "gpt-oss-20b": "gpt_oss_thinking_budget_2048_v1",
    "gpt-oss-120b": "gpt_oss_thinking_budget_2048_v1",
    "qwen3.5-4b": "qwen_thinking_history_eos_guard_2048_v1",
    "qwen3.6-27b": "qwen36_27b_thinking_history_compat_2048_v1",
    "qwen3.6-35b-a3b": "qwen_thinking_history_eos_guard_2048_v1",
    "qwen3.8-27b": "qwen38_thinking_history_eos_guard_2048_v1",
    "nemotron-nano-9b-v2": NEMOTRON_THINKING_EOS_GUARD_EXECUTION_PROFILE,
    "nemotron-super-49b-v1-5-fp8": NEMOTRON_THINKING_EOS_GUARD_EXECUTION_PROFILE,
    "nemotron-cascade-2-30b-a3b": NEMOTRON_FORCE_NONEMPTY_CONTENT_EXECUTION_PROFILE,
}

OPEN_WEIGHT_COMPARISON_MAX_MODEL_LEN_BY_MODEL_KEY = {
    key: 65536 for key in MODEL_KEYS
}
OPEN_WEIGHT_COMPARISON_MAX_MODEL_LEN_BY_MODEL_KEY.update(
    {
        "gemma2-27b": 8192,
        "qwen2.5-32b": 32768,
        "gemma2-9b": 8192,
        "qwen2.5-7b": 32768,
        "qwen3-8b": 40960,
    }
)
OPEN_WEIGHT_COMPARISON_HOST_MEMORY_GB_BY_MODEL_KEY = {
    key: 128 for key in MODEL_KEYS
}
OPEN_WEIGHT_COMPARISON_HOST_MEMORY_GB_BY_MODEL_KEY.update(
    {
        "gpt-oss-120b": 192,
        "llama3.1-70b": 192,
        "llama3.3-70b": 192,
    }
)


def serving_config_for_model(model_key: str) -> ServingConfig:
    """Return the shared serving profile plus registered model exceptions."""

    try:
        spec = VLLM_MODEL_SPECS[model_key]
    except KeyError as exc:
        raise ValueError(f"unknown registered open-weight model: {model_key}") from exc
    return ServingConfig(
        mode=OPEN_WEIGHT_COMPARISON_EXECUTION_MODE,
        parallel_games=OPEN_WEIGHT_COMPARISON_MAX_PARALLEL_GAMES,
        capture_activations=False,
        capture_profile=None,
        profile_id=OPEN_WEIGHT_COMPARISON_SERVING_PROFILE,
        dtype=OPEN_WEIGHT_COMPARISON_DTYPE,
        max_num_seqs=OPEN_WEIGHT_COMPARISON_MAX_NUM_SEQS,
        prefix_cache_mode=OPEN_WEIGHT_COMPARISON_PREFIX_CACHE_MODE,
        gpu_type=OPEN_WEIGHT_COMPARISON_GPU_TYPE,
        gpu_count=spec.tensor_parallel_size,
        tensor_parallel_size=spec.tensor_parallel_size,
        sampling_mode=OPEN_WEIGHT_COMPARISON_SAMPLING_MODE,
        thinking_token_budget=(
            OPEN_WEIGHT_COMPARISON_THINKING_TOKEN_BUDGET if spec.thinking else None
        ),
        reasoning_history_mode=spec.reasoning_history_mode,
        execution_profile=OPEN_WEIGHT_COMPARISON_EXECUTION_PROFILE_BY_MODEL_KEY[
            model_key
        ],
        cuda_module=OPEN_WEIGHT_COMPARISON_CUDA_MODULE,
        vllm_version=OPEN_WEIGHT_COMPARISON_VLLM_VERSION,
    )


def serving_profile_metadata(
    model_key: str,
    *,
    runtime_vllm_version: str | None = None,
    execution_profile: str | None = None,
) -> dict[str, Any]:
    """Return JSON-safe profile provenance for a run or pseudocode manifest."""

    metadata = asdict(serving_config_for_model(model_key))
    if execution_profile is not None:
        metadata["execution_profile"] = execution_profile
    if (metadata["execution_profile"] in {
            NEMOTRON_THINKING_COMPAT_EXECUTION_PROFILE,
            NEMOTRON_THINKING_EOS_GUARD_EXECUTION_PROFILE,
            NEMOTRON_SUPER_HANDOFF_EXECUTION_PROFILE,
        }
            and model_key not in NEMOTRON_THINKING_COMPAT_MODEL_KEYS
            and model_key != NEMOTRON_SUPER_HANDOFF_MODEL_KEY):
        raise ValueError("Nemotron thinking compatibility requires Nano or Super")
    if (metadata["execution_profile"] == NEMOTRON_SUPER_HANDOFF_EXECUTION_PROFILE
            and model_key != NEMOTRON_SUPER_HANDOFF_MODEL_KEY):
        raise ValueError("Nemotron handoff compatibility is restricted to Super v1.5")
    metadata["expected_vllm_version"] = OPEN_WEIGHT_COMPARISON_VLLM_VERSION
    if runtime_vllm_version is not None:
        metadata["vllm_version"] = runtime_vllm_version
    metadata["model_key"] = model_key
    spec = VLLM_MODEL_SPECS[model_key]
    if model_key in NVIDIA_EXTENSION_MODEL_KEYS:
        metadata["checkpoint"] = {
            "model_id": spec.served_model,
            "revision": spec.checkpoint_revision,
            "architecture": spec.architecture,
            "weight_format": spec.weight_format,
            "quantization_method": spec.quantization_method,
            "trust_remote_code": spec.trust_remote_code,
            "reasoning_parser": spec.reasoning_parser,
            "mamba_ssm_cache_dtype": spec.mamba_ssm_cache_dtype,
        }
    exceptions = {
        "tensor_parallel_size": metadata["tensor_parallel_size"],
        "gpu_count": metadata["gpu_count"],
        "execution_profile": metadata["execution_profile"],
        "max_model_len": OPEN_WEIGHT_COMPARISON_MAX_MODEL_LEN_BY_MODEL_KEY[
            model_key
        ],
        "max_output_tokens": VLLM_MODEL_SPECS[model_key].max_output_tokens,
    }
    if model_key in NVIDIA_EXTENSION_MODEL_KEYS:
        compatibility: dict[str, Any] = {
            "trust_remote_code": spec.trust_remote_code,
            "reasoning_parser": spec.reasoning_parser,
            "mamba_ssm_cache_dtype": spec.mamba_ssm_cache_dtype,
            "quantization_method": spec.quantization_method,
            "weight_format": spec.weight_format,
            "force_nonempty_content": True,
        }
        if metadata["execution_profile"] == NEMOTRON_TEXT_BOUNDARY_COMPAT_EXECUTION_PROFILE:
            project_root = Path(__file__).resolve().parent.parent
            compatibility["reasoning_end_compatibility"] = {
                "mode": "decoded_text_boundary_v1",
                "files": {
                    relative_path: hashlib.sha256(
                        (project_root / relative_path).read_bytes()
                    ).hexdigest()
                    for relative_path in NEMOTRON_TEXT_BOUNDARY_COMPAT_FILES
                },
            }
        if (
            metadata["execution_profile"]
            == NEMOTRON_SUPER_STRUCTURED_OUTPUT_EXECUTION_PROFILE
        ):
            compatibility["structured_outputs_enable_in_reasoning"] = True
        if metadata["execution_profile"] in {
                NEMOTRON_THINKING_COMPAT_EXECUTION_PROFILE,
                NEMOTRON_THINKING_EOS_GUARD_EXECUTION_PROFILE,
                NEMOTRON_SUPER_HANDOFF_EXECUTION_PROFILE,
        }:
            is_v4 = metadata["execution_profile"] == NEMOTRON_SUPER_HANDOFF_EXECUTION_PROFILE
            if (is_v4 and model_key != NEMOTRON_SUPER_HANDOFF_MODEL_KEY) or (
                    not is_v4 and model_key not in NEMOTRON_THINKING_COMPAT_MODEL_KEYS):
                raise ValueError("Nemotron thinking compatibility requires Nano or Super")
            project_root = Path(__file__).resolve().parent.parent
            is_v3 = metadata["execution_profile"] == NEMOTRON_THINKING_EOS_GUARD_EXECUTION_PROFILE
            if is_v4:
                compatibility["thinking_boundary_budget_compatibility"] = {
                    "mode": "completion_text_boundaries_eos_guard_json_handoff_v4",
                    "worker_class": NEMOTRON_THINKING_EOS_GUARD_WORKER_CLASS,
                    "files": {
                        path: hashlib.sha256((project_root / path).read_bytes()).hexdigest()
                        for path in NEMOTRON_SUPER_HANDOFF_FILES
                    },
                    "structured_manager_sources": dict(NEMOTRON_SUPER_HANDOFF_MANAGER_SOURCES),
                }
            else:
                compatibility["thinking_boundary_budget_compatibility"] = {
                    "mode": "completion_text_boundaries_eos_guard_v3" if is_v3 else "completion_text_boundaries_v2",
                    "worker_class": NEMOTRON_THINKING_EOS_GUARD_WORKER_CLASS if is_v3 else NEMOTRON_THINKING_WORKER_CLASS,
                    "files": {
                        path: hashlib.sha256((project_root / path).read_bytes()).hexdigest()
                        for path in (NEMOTRON_THINKING_EOS_GUARD_FILES if is_v3 else NEMOTRON_THINKING_COMPAT_FILES)
                    },
                }
            compatibility["structured_outputs_enable_in_reasoning"] = False
        exceptions["model_compatibility"] = compatibility
    metadata["model_specific_exceptions"] = exceptions
    return metadata


def campaign_matrix(
    model_keys: tuple[str, ...] = OPEN_WEIGHT_COMPARISON_MODEL_KEYS,
) -> tuple[dict[str, Any], ...]:
    """Return an explicit roster's resource matrix; default preserves the 20-model cohort."""

    if not model_keys or len(set(model_keys)) != len(model_keys):
        raise ValueError("model roster must be non-empty and contain no duplicates")
    unknown = set(model_keys) - set(MODEL_KEYS)
    if unknown:
        raise ValueError(f"unknown registered models in roster: {sorted(unknown)}")

    return tuple(
        {
            "model_key": model_key,
            "execution_profile": serving_config_for_model(model_key).execution_profile,
            "tensor_parallel_size": serving_config_for_model(model_key).tensor_parallel_size,
            "gpu_type": OPEN_WEIGHT_COMPARISON_GPU_TYPE,
            "host_memory_gb": OPEN_WEIGHT_COMPARISON_HOST_MEMORY_GB_BY_MODEL_KEY[
                model_key
            ],
        }
        for model_key in model_keys
    )


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("json", "tsv"), default="tsv")
    parser.add_argument(
        "--roster",
        choices=(
            "comparison",
            "nvidia-extension",
            "v2-ablation",
            "v3-comparison",
            "v4-comparison",
            "v5-comparison",
        ),
        default="comparison",
    )
    args = parser.parse_args()
    roster = {
        "comparison": OPEN_WEIGHT_COMPARISON_MODEL_KEYS,
        "nvidia-extension": NVIDIA_EXTENSION_MODEL_KEYS,
        "v2-ablation": OPEN_WEIGHT_V2_ABLATION_MODEL_KEYS,
        "v3-comparison": OPEN_WEIGHT_V3_COMPARISON_MODEL_KEYS,
        "v4-comparison": OPEN_WEIGHT_V4_COMPARISON_MODEL_KEYS,
        "v5-comparison": OPEN_WEIGHT_V5_COMPARISON_MODEL_KEYS,
    }[args.roster]
    matrix = campaign_matrix(roster)
    if args.format == "json":
        print(json.dumps(matrix, indent=2, sort_keys=True))
    else:
        for row in matrix:
            print(
                "\t".join(
                    str(row[field])
                    for field in (
                        "model_key",
                        "execution_profile",
                        "tensor_parallel_size",
                        "host_memory_gb",
                    )
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
