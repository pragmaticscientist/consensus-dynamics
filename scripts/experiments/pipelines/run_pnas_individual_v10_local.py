"""Run one registered V10 local-model campaign against an already-started vLLM.

The Slurm launcher owns model startup. This module owns V10 task identities,
write-free preflight, game journals, artifact checks, and bounded execution.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import urlsplit
from urllib.request import urlopen

from consensus_dynamics import pnas_individual_v10 as pnas_v10
from consensus_dynamics.experiment import (
    INFORMATION_VARIANT_BASELINE,
    INITIALIZATION_EXACT_CORRECT_SUPPORT,
    INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
    PROMPT_VERSION_V10,
    run_stay_switch_experiment,
    role_instructions,
    rules_for_instruction_variant,
)
from consensus_dynamics.experiment_config import ExperimentSpec
from consensus_dynamics.core import ExperimentError
from consensus_dynamics.open_weight_campaign import (
    OPEN_WEIGHT_COMPARISON_MAX_MODEL_LEN_BY_MODEL_KEY,
    serving_config_for_model,
    serving_profile_metadata,
)
from consensus_dynamics.open_weight_sampling import resolve_sampling
from consensus_dynamics.paths import REPOSITORY_ROOT
from consensus_dynamics.storage import temporary_sibling
from consensus_dynamics.validation import ValidationError, load_artifact, validate_artifact
from consensus_dynamics.vllm import VLLMStaySwitchClient
from consensus_dynamics.vllm_model_registry import VLLM_MODEL_SPECS


SERIAL_SERVING_PROFILE = "gemma_online_mixture_h100_serial_v1"
LOCAL_FAMILIES = frozenset({"all-supports", "clues", *pnas_v10.FIGURE5_FAMILIES, *pnas_v10.SUPPLEMENT_DESIGNS,
                            *pnas_v10.POPULATION_FAMILIES.values()})

SOURCE_FILES = (
    "consensus_dynamics/experiment.py",
    "consensus_dynamics/experiment_config.py",
    "consensus_dynamics/open_weight_campaign.py",
    "consensus_dynamics/open_weight_sampling.py",
    "consensus_dynamics/pnas_individual_v10.py",
    "consensus_dynamics/validation.py",
    "consensus_dynamics/vllm.py",
    "consensus_dynamics/vllm_model_registry.py",
    "scripts/experiments/pipelines/run_pnas_individual_v10_local.py",
)


def shared_runner():
    """Load the repository CLI without resolving Python's installed `vllm`."""
    name = "_amos_pnas_v10_assigned_support_grid_runner"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, REPOSITORY_ROOT / "vllm/run_pnas_v10_assigned_support_grid.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def require_scientific_game(game: dict[str, Any]) -> None:
    """Exclude diagnostic cells using frozen execution identity, never paths."""
    config = game.get("config", {})
    if not isinstance(config, dict):
        return  # The native artifact validator reports malformed config.
    metadata = config.get("execution_metadata", {})
    for record in (game, config, metadata):
        if not isinstance(record, dict):
            continue
        if record.get("smoke") is True or record.get("diagnostic_smoke") is True:
            raise ValueError("diagnostic smoke cannot supply a scientific V10 cell or parent")
        for key in ("campaign_tag", "campaign_id", "tag"):
            value = record.get(key)
            if isinstance(value, str) and "smoke" in value.split("-"):
                raise ValueError("diagnostic smoke cannot supply a scientific V10 cell or parent")


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: Any, *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        return
    temporary = temporary_sibling(path)
    try:
        temporary.write_text(
            json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class LocalTask:
    family: str
    design_id: str | None
    support: int
    replicate: int
    seed: int
    prompt_condition: str | None
    memory_condition: str | None
    population_size: int
    random_agent_count: int = 0
    majority_follower_count: int = 0
    role_disclosure: str | None = None
    role_disclosure_count: int | None = None

    @property
    def initial_correct_support(self) -> int:
        """Expose the shared registered-cell selector's support interface."""
        return self.support

    @property
    def task_id(self) -> str:
        fields = [self.family]
        if self.prompt_condition:
            fields.append(self.prompt_condition)
        if self.memory_condition:
            fields.append(self.memory_condition)
        if self.random_agent_count or self.majority_follower_count:
            fields.extend((f"kr-{self.random_agent_count:02d}", f"km-{self.majority_follower_count:02d}"))
        if self.role_disclosure is not None:
            fields.extend((self.role_disclosure, f"k-{self.role_disclosure_count:02d}"))
        fields.extend((f"n-{self.population_size:02d}", f"support-{self.support:02d}", f"rep-{self.replicate:02d}"))
        return "/".join(fields)

    def identity(self, *, model_key: str, campaign_tag: str, protocol: str) -> dict[str, Any]:
        return {
            **asdict(self), "task_id": self.task_id, "model_key": model_key,
            "campaign_tag": campaign_tag, "protocol": protocol,
            "num_rounds": pnas_v10.NUM_ROUNDS,
            "post_consensus_rounds": None,
            "initialization": INITIALIZATION_EXACT_CORRECT_SUPPORT,
            "objective": "individual",
        }


def _design_for_family(family: str) -> str:
    for population, key in pnas_v10.POPULATION_FAMILIES.items():
        if family == key:
            return pnas_v10.POPULATION_DESIGNS[population]
    if family in pnas_v10.SUPPLEMENT_DESIGNS:
        return pnas_v10.SUPPLEMENT_DESIGNS[family]
    if family == "risk-majority-mixtures":
        return pnas_v10.RISK_MAJORITY_DESIGN
    if family in pnas_v10.FIGURE5_MAIN_DESIGNS:
        return pnas_v10.FIGURE5_MAIN_DESIGNS[family]
    if family == "clues":
        return pnas_v10.CLUE_DESIGN
    if family != "all-supports":raise ValueError("V10 local supports only the full100 baseline")
    return pnas_v10.BASELINE_DESIGN

def _validate_selection(family: str, model_key: str, condition: str | None) -> None:
    if family in pnas_v10.POPULATION_FAMILIES.values():
        if model_key != "gemma4-31b" or condition is not None:
            raise ValueError("the V10 local scaling grid requires homogeneous baseline Gemma")
        pnas_v10.check_appendix_population_contract()
        return
    if family in pnas_v10.SUPPLEMENT_DESIGNS:
        registered = pnas_v10.family(family)
        if model_key not in registered.models or condition not in registered.conditions:
            raise ValueError("V10 supplement requires its registered model and condition")
        pnas_v10.check_supplement_contract()
        return
    if (family, model_key, condition) == ("risk-majority-mixtures", "gemma4-31b", pnas_v10.CAUTION_CONDITION):
        pnas_v10.check_risk_majority_contract()
        return
    if family in pnas_v10.FIGURE5_MAIN_DESIGNS:
        if model_key != "gemma4-31b" or condition not in pnas_v10.family(family).conditions:
            raise ValueError("V10 Figure 5 requires the registered Gemma model and treatment")
        pnas_v10.check_figure5_contract()
        return
    if family == "clues" and model_key == "gemma4-31b" and condition in pnas_v10.CLUES:
        pnas_v10.check_clue_contract()
        return
    if family != "all-supports" or model_key != "gemma4-31b" or condition is not None:
        raise ValueError("V10 local requires the unclued Gemma4-31B full100 baseline")


def _scripted_compositions() -> tuple[tuple[int, int], ...]:
    return tuple((random_count, majority_count)
                 for random_count in range(9)
                 for majority_count in range(9 - random_count))


def _balanced_composition_shards(
    compositions: tuple[tuple[int, ...], ...],
    *,
    gemma_count,
    order_key,
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    shards: list[list[tuple[int, ...]]] = [[], []]
    loads = [0, 0]
    for composition in sorted(compositions, key=lambda value: order_key(value, gemma_count(value))):
        shard = min(range(2), key=lambda index: (loads[index], len(shards[index]), index))
        shards[shard].append(composition)
        loads[shard] += gemma_count(composition)
    return tuple(tuple(sorted(shard)) for shard in shards)


def _all_tasks(family: str, model_key: str, condition: str | None, tag: str) -> tuple[LocalTask, ...]:
    _validate_selection(family, model_key, condition)
    design = _design_for_family(family)
    population_size = pnas_v10.family(family).population_size
    supports = pnas_v10.supports_for_design(design) if design is not None else pnas_v10.SUPPORTS
    seeds = pnas_v10.seeds_for_family(family)
    prompt_condition = condition if family in {"format-baseline", "clues", "coordination-v2", "caution-punishment", "figure5-caution-controls", "ablations", "risk-random-mixtures", "risk-majority-mixtures"} else None
    memory_condition = condition if family == "memory" else None
    tasks: list[LocalTask] = []
    if family == "scripted-mixtures":
        for support in supports:
            for count in range(1, 9):
                for replicate, seed in enumerate(seeds, 1):
                    tasks.append(LocalTask(family, design, support, replicate, seed, None, None,
                                           10, count if condition == "random" else 0,
                                           count if condition == "majority" else 0))
    elif family in ("risk-random-mixtures", "risk-majority-mixtures"):
        for support in supports:
            for count in range(1, 9):
                for replicate, seed in enumerate(seeds, 1):
                    tasks.append(LocalTask(family, design, support, replicate, seed,
                                           prompt_condition, None, 10,
                                           count if family == "risk-random-mixtures" else 0,
                                           count if family == "risk-majority-mixtures" else 0))
    elif family == "disclosed-mixtures":
        if model_key != "gemma4-31b":
            raise ValueError("disclosed mixtures are registered for Gemma4-31B")
        for support in supports:
            for count in range(1, 9):
                for replicate, seed in enumerate(seeds, 1):
                    tasks.append(LocalTask(family, design, support, replicate, seed, None, None,
                        10, count if condition == "random" else 0,
                        count if condition == "majority" else 0,
                        condition, count))
    else:
        for support in supports:
            for replicate, seed in enumerate(seeds, 1):
                tasks.append(LocalTask(family, design, support, replicate, seed,
                    prompt_condition, memory_condition, population_size))
    return tuple(tasks)


def _selected_tasks(
    family: str, tasks: tuple[LocalTask, ...], shard_index: int, shard_count: int,
) -> tuple[LocalTask, ...]:
    if type(shard_count) is not int or shard_count < 1 or type(shard_index) is not int or not 0 <= shard_index < shard_count:
        raise ValueError("shard index/count must select a valid non-negative shard")
    if family == "risk-random-mixtures" and shard_count not in (1, 2, 4):
        raise ValueError("revised V10 risk/random permits one, two or four serial workload shards")
    if family in {"scripted-mixtures", "disclosed-mixtures"}:
        if shard_count < 2 or shard_count % 2:
            raise ValueError("V10 composition shards must subdivide the two registered shards equally")
        subdivisions = shard_count // 2
        registered_shard, subdivision = divmod(shard_index, subdivisions)
        if family == "scripted-mixtures":
            compositions = _scripted_compositions()
            shards = _balanced_composition_shards(
                compositions,
                gemma_count=lambda pair: 9 - pair[0] - pair[1],
                order_key=lambda pair, gemma: (-gemma, pair[0], pair[1]),
            )
            membership = set(shards[registered_shard])
            registered = tuple(task for task in tasks if (task.random_agent_count, task.majority_follower_count) in membership)
            return tuple(task for ordinal, task in enumerate(registered) if ordinal % subdivisions == subdivision)
        counts = tuple((count,) for count in range(1, 9))
        shards = _balanced_composition_shards(
            counts,
            gemma_count=lambda item: 9 - item[0],
            order_key=lambda item, gemma: (-gemma, item[0]),
        )
        membership = {item[0] for item in shards[registered_shard]}
        registered = tuple(task for task in tasks if task.role_disclosure_count in membership)
        return tuple(task for ordinal, task in enumerate(registered) if ordinal % subdivisions == subdivision)
    return tuple(task for ordinal, task in enumerate(tasks) if ordinal % shard_count == shard_index)


def select_memory_task_cells(tasks: tuple[LocalTask, ...], cells: str) -> tuple[LocalTask, ...]:
    """Select existing memory, clue or caution/punishment cells without changing identity."""
    if (not tasks or len({task.family for task in tasks}) != 1
            or tasks[0].family not in ("memory", "caution-punishment", "format-baseline", "clues", "coordination-v2", "other-models")):
        raise ValueError("task-cell selection is registered only for memory, clues and caution-punishment")
    return shared_runner().select_task_cells(tasks, cells)


def _protocol(task: LocalTask) -> str:
    return pnas_v10.protocol_id(
        condition=task.prompt_condition,
        family=task.design_id,
        population_size=task.population_size,
        memory_condition=task.memory_condition,
        role_disclosure=task.role_disclosure,
    )


def _game_stem(task: LocalTask) -> str:
    readable = re.sub(r"[^a-zA-Z0-9-]+", "-", task.task_id).strip("-").replace("/", "-")
    return f"{readable}-seed-{task.seed}"


def _task_hash(task: LocalTask, model_key: str, tag: str) -> str:
    return sha256_json(task.identity(model_key=model_key, campaign_tag=tag, protocol=_protocol(task)))


def _serial_profile_needed(family: str) -> bool:
    return family in {"disclosed-mixtures", "risk-random-mixtures", "risk-majority-mixtures"}


def serving_config_for_family(family: str, model_key: str):
    profile = serving_config_for_model(model_key)
    if _serial_profile_needed(family):
        if model_key != "gemma4-31b":
            raise ValueError("the serial V10 mixture profile is restricted to Gemma4-31B")
        profile = replace(profile, profile_id=SERIAL_SERVING_PROFILE, parallel_games=1)
    expected_parallel = 1 if _serial_profile_needed(family) else 2
    if (
        profile.mode != "compiled" or profile.gpu_type != "h100"
        or profile.tensor_parallel_size != VLLM_MODEL_SPECS[model_key].tensor_parallel_size
        or profile.gpu_count != profile.tensor_parallel_size
        or profile.parallel_games != expected_parallel or profile.max_num_seqs != 10
        or profile.capture_activations or profile.sampling_mode != "model_recommended"
        or profile.prefix_cache_mode != "enabled" or profile.dtype != "bfloat16"
        or profile.execution_profile != serving_config_for_model(model_key).execution_profile
    ):
        raise ValueError("registered V10 local serving profile has changed")
    return profile


def _client_force_profiles() -> frozenset[str]:
    runner = shared_runner()
    return runner.EXECUTION_PROFILE_NEMOTRON_FORCE_CONTENT_PROFILES


def build_client(
    model_key: str,
    base_url: str,
    seed: int,
    agent_index: int,
    *,
    memory_condition: str | None = None,
) -> VLLMStaySwitchClient:
    """Build one private-history client with the model's registered parameters."""
    try:
        spec = VLLM_MODEL_SPECS[model_key]
    except KeyError as exc:
        raise ValueError(f"unknown registered vLLM model: {model_key}") from exc
    profile = serving_config_for_model(model_key)
    if memory_condition is not None and memory_condition not in pnas_v10.V10_MEMORY_CONDITIONS:
        raise ValueError(f"unsupported V10 memory condition: {memory_condition!r}")
    sampling = resolve_sampling(model_key, profile.sampling_mode)
    return VLLMStaySwitchClient(
        base_url=base_url, model=spec.served_model, sampling_seed=seed,
        agent_index=agent_index, **sampling.parameters.request_parameters(),
        max_output_tokens=spec.max_output_tokens, thinking=spec.thinking,
        thinking_interface=spec.thinking_interface,
        preserve_reasoning_history=(spec.reasoning_history_mode == "all_turns"),
        memory_condition=memory_condition,
        force_nonempty_content=profile.execution_profile in _client_force_profiles(),
        thinking_token_budget=profile.thinking_token_budget,
        reasoning_effort=spec.reasoning_effort,
        instruction_transport=spec.instruction_transport,
        request_retry_profile="none",
    )


def _paths(task: LocalTask, output_root: Path) -> tuple[Path, Path]:
    stem = _game_stem(task)
    return output_root / "games" / f"{stem}.json", output_root / "task-journals" / f"{stem}.started.json"


def _validate_task_artifact(
    path: Path, task: LocalTask, *, model_key: str, tag: str,
    definition_sha256: str, campaign_id: str, model_revision: str | None,
) -> dict[str, Any]:
    result = load_artifact(path)
    validate_artifact(result, label=str(path))
    config = result["config"]
    metadata = config.get("execution_metadata")
    protocol = _protocol(task)
    expected = {
        "model": VLLM_MODEL_SPECS[model_key].served_model,
        "num_agents": task.population_size,
        "num_rounds": pnas_v10.NUM_ROUNDS,
        "post_consensus_rounds": None,
        "initialization": INITIALIZATION_EXACT_CORRECT_SUPPORT,
        "initial_correct_support": task.support,
        "information_variant": INFORMATION_VARIANT_BASELINE,
        "instruction_variant": INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
        "prompt_version": PROMPT_VERSION_V10,
        "memory_condition": task.memory_condition,
        "prompt_condition": task.prompt_condition,
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValidationError(f"{path}: artifact config differs from the registered task")
    if result.get("seed") != task.seed or result.get("protocol") != protocol:
        raise ValidationError(f"{path}: seed or protocol differs from the registered task")
    rounds = result.get("rounds")
    if (type(rounds) is not list or [row.get("round") for row in rounds] != list(range(pnas_v10.NUM_ROUNDS))
            or result.get("summary", {}).get("termination_reason") != "max_rounds"):
        raise ValidationError(f"{path}: artifact is not a complete R0--R15 game")
    if type(metadata) is not dict or metadata.get("prompt_version") != PROMPT_VERSION_V10:
        raise ValidationError(f"{path}: V10 prompt provenance is missing")
    if metadata.get("instruction_variant") != INSTRUCTION_VARIANT_INDIVIDUAL_GOAL:
        raise ValidationError(f"{path}: V10 instruction variant is missing")
    if (metadata.get("campaign_family") != pnas_v10.CAMPAIGN_FAMILY
            or metadata.get("family_key") != task.family
            or metadata.get("campaign_id") != campaign_id
            or metadata.get("campaign_tag") != tag
            or metadata.get("task_sha256") != _task_hash(task, model_key, tag)
            or metadata.get("campaign_definition_sha256") != definition_sha256
            or metadata.get("model_revision") != model_revision):
        raise ValidationError(f"{path}: local campaign provenance differs from the frozen task")
    if task.design_id is None:
        if "protocol_variant" in config:
            raise ValidationError(f"{path}: generic V10 task unexpectedly records a protocol variant")
    elif config.get("protocol_variant") != task.design_id:
        raise ValidationError(f"{path}: protocol variant differs from registered task")
    if task.random_agent_count or task.majority_follower_count:
        if (len(config.get("random_agent_indices", [])) != task.random_agent_count
                or len(config.get("majority_follower_indices", [])) != task.majority_follower_count):
            raise ValidationError(f"{path}: scripted mixture role assignment differs")
    if task.role_disclosure is not None:
        if (config.get("disclosed_role") != task.role_disclosure
                or config.get("disclosed_role_count") != task.role_disclosure_count
                or len(config.get("random_agent_indices", [])) != task.random_agent_count
                or len(config.get("majority_follower_indices", [])) != task.majority_follower_count):
            raise ValidationError(f"{path}: disclosed roles differ from the registered task")
    if task.memory_condition is not None:
        if config.get("memory_treatment_fingerprint") != pnas_v10.memory_fingerprint(task.memory_condition):
            raise ValidationError(f"{path}: memory treatment fingerprint differs")
    return result


def _runner_args(
    *, model_key: str, model_path: Path, base_url: str, output_root: Path,
    job_id: str, campaign_id: str, family: str, condition: str | None,
):
    spec = VLLM_MODEL_SPECS[model_key]
    profile = serving_config_for_family(family, model_key)
    argv = [
        "--base-url", base_url,
        "--model-key", model_key,
        "--model-path", str(model_path),
        "--campaign-id", campaign_id,
        "--request-retry-profile", "none",
        "--execution-profile", profile.execution_profile,
        "--output-dir", str(output_root),
        "--job-id", job_id,
        "--instruction-variant", INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
        "--prompt-version", PROMPT_VERSION_V10,
        "--campaign-design", _design_for_family(family),
        "--replicates", str(len(pnas_v10.seeds_for_family(family))),
        "--sampling-mode", profile.sampling_mode,
        "--prefix-cache-mode", profile.prefix_cache_mode,
        "--max-output-tokens", str(spec.max_output_tokens),
        "--thinking", "native" if spec.thinking else "disabled",
        "--thinking-interface", spec.thinking_interface,
        "--reasoning-effort", spec.reasoning_effort or "none",
        "--reasoning-history-mode", profile.reasoning_history_mode,
        "--vllm-model-runner", "v2" if spec.use_v2_model_runner else "v1",
        "--vllm-execution-mode", profile.mode,
        "--vllm-max-model-len", str(OPEN_WEIGHT_COMPARISON_MAX_MODEL_LEN_BY_MODEL_KEY[model_key]),
        "--vllm-max-num-seqs", str(profile.max_num_seqs),
        "--vllm-tensor-parallel-size", str(spec.tensor_parallel_size),
        "--vllm-gpu-memory-utilization", str(spec.gpu_memory_utilization),
        "--vllm-structured-output-backend", "xgrammar",
        "--max-parallel-games", str(profile.parallel_games),
        "--serving-profile", profile.profile_id,
    ]
    runner = shared_runner()
    if profile.thinking_token_budget is not None:
        argv += ["--thinking-token-budget", str(profile.thinking_token_budget)]
    template_hash = runner.REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256_BY_MODEL_KEY.get(model_key)
    if template_hash is not None:
        argv += ["--reasoning-history-template-override-sha256", template_hash]
    eos_profiles = {runner.EXECUTION_PROFILE_QWEN_THINKING_HISTORY_EOS_GUARD_2048_V1,
                    runner.EXECUTION_PROFILE_QWEN38_THINKING_HISTORY_EOS_GUARD_2048_V1}
    if profile.execution_profile not in eos_profiles:
        argv += ["--vllm-disable-any-whitespace"]
    else:
        argv += ["--vllm-qwen-reasoning-eos-guard"]
    if profile.execution_profile == runner.EXECUTION_PROFILE_GPT_OSS_THINKING_BUDGET_2048_V1:
        argv += ["--vllm-reasoning-config", json.dumps(runner.GPT_OSS_REASONING_CONFIG)]
    elif profile.execution_profile.startswith("qwen") or profile.execution_profile in _client_force_profiles():
        argv += ["--vllm-reasoning-config", json.dumps(runner.QWEN_REASONING_CONFIG)]
    args = shared_runner().parse_args(
        argv,
        additional_campaign_designs=(*pnas_v10.DESIGNS, *pnas_v10.FIGURE5_MAIN_DESIGNS.values(),
                                     *pnas_v10.SUPPLEMENT_DESIGNS.values(), *pnas_v10.POPULATION_DESIGNS.values()),
        additional_serving_profiles=(SERIAL_SERVING_PROFILE,),
    )
    args.prompt_condition = condition if family in {"format-baseline", "clues", "coordination-v2", "caution-punishment", "figure5-caution-controls", "ablations", "risk-random-mixtures", "risk-majority-mixtures"} else None
    args.memory_condition = condition if family == "memory" else None
    return args


def _execution_metadata(args, task: LocalTask, *, campaign_id: str, tag: str,
                        model_key: str, definition_sha256: str, model_revision: str,
                        code_commit: str) -> dict[str, Any]:
    spec = VLLM_MODEL_SPECS[model_key]
    profile = serving_config_for_family(task.family, model_key)
    protocol = _protocol(task)
    args.campaign_id = campaign_id
    args.experiment_spec_override = ExperimentSpec(
        model=spec.served_model,
        objective="individual",
        protocol=protocol,
        prompt_version=PROMPT_VERSION_V10,
        initialization=INITIALIZATION_EXACT_CORRECT_SUPPORT,
        initial_conditions=pnas_v10.supports_for_design(task.design_id) if task.design_id else pnas_v10.SUPPORTS,
        seeds=pnas_v10.seeds_for_family(task.family),
        treatment=task.prompt_condition or task.memory_condition or task.family,
        sampling_mode=profile.sampling_mode,
        campaign_id=campaign_id,
        provenance=(
            ("campaign_family", pnas_v10.CAMPAIGN_FAMILY),
            ("family_key", task.family),
            ("population_size", task.population_size),
        ),
    )
    args.serving_config_override = profile
    serving = serving_profile_metadata(
        model_key, runtime_vllm_version=args.vllm_version if hasattr(args, "vllm_version") else None,
        execution_profile=profile.execution_profile,
    )
    serving.update(asdict(profile))
    args.serving_metadata_override = serving
    metadata = shared_runner().execution_metadata(args)
    metadata.update({
        "campaign_family": pnas_v10.CAMPAIGN_FAMILY,
        "campaign_design": task.design_id,
        "family_key": task.family,
        "campaign_tag": tag,
        "task_id": task.task_id,
        "task_sha256": _task_hash(task, model_key, tag),
        "campaign_definition_sha256": definition_sha256,
        "prompt_version": PROMPT_VERSION_V10,
        "instruction_variant": INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
        "model_revision": model_revision,
        "code_commit": code_commit,
        "task": task.identity(model_key=model_key, campaign_tag=tag, protocol=protocol),
    })
    if task.memory_condition:
        metadata.update({
            "memory_treatment": {"campaign_family": pnas_v10.MEMORY_DESIGN,
                                 "condition": task.memory_condition},
            "memory_treatment_fingerprint": pnas_v10.memory_fingerprint(task.memory_condition),
        })
    if task.role_disclosure is not None:
        metadata.update(role_disclosure=task.role_disclosure,
                        role_disclosure_count=task.role_disclosure_count)
    return metadata


def _default_model_path(model_key: str) -> Path:
    spec = VLLM_MODEL_SPECS[model_key]
    model_root = Path(os.environ.get("AMOS_MODEL_ROOT", str(Path.cwd() / "checkpoints")))
    return model_root / spec.model_dir


def _validate_loopback_base_url(base_url: str) -> str:
    try:
        parsed = urlsplit(base_url)
        port = parsed.port
    except ValueError as exc:
        raise ValueError("base URL must be a valid local vLLM /v1 endpoint") from exc
    if (parsed.scheme != "http" or parsed.hostname != "127.0.0.1"
            or port is None or not 1 <= port <= 65535
            or parsed.path.rstrip("/") != "/v1"
            or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment):
        raise ValueError("local V10 driver requires an http://127.0.0.1:<port>/v1 endpoint")
    return f"http://127.0.0.1:{port}/v1"


def _validate_live_server(base_url: str, model_key: str) -> None:
    endpoint = f"{_validate_loopback_base_url(base_url)}/models"
    try:
        with urlopen(endpoint, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(f"cannot read local vLLM model identity: {type(exc).__name__}: {exc}") from exc
    records = payload.get("data") if type(payload) is dict else None
    served_model = VLLM_MODEL_SPECS[model_key].served_model
    if type(records) is not list or not any(
        type(row) is dict and row.get("id") == served_model for row in records
    ):
        raise RuntimeError(f"local vLLM endpoint does not serve registered model {served_model!r}")


def _validate_snapshot(model_path: Path) -> tuple[str | None, dict[str, str]]:
    if not model_path.is_dir() or not (model_path / ".download-complete").is_file() or not (model_path / "config.json").is_file():
        raise ValueError(f"model snapshot is incomplete: {model_path}")
    if not ((model_path / "model.safetensors.index.json").is_file() or (model_path / "model.safetensors").is_file()):
        raise ValueError(f"model snapshot has no indexed or single-file safetensors layout: {model_path}")
    if any(model_path.rglob("*.incomplete")):
        raise ValueError(f"model snapshot contains incomplete files: {model_path}")
    revision = shared_runner().read_model_revision(model_path)
    hashes = {name: sha256_file(model_path / name) for name in (".download-complete", "config.json")}
    return revision, hashes


def build_plan(options) -> tuple[dict[str, Any], tuple[LocalTask, ...], Path, str | None]:
    pnas_v10.validate_tag(options.campaign_tag)
    _validate_selection(options.family, options.model, options.condition)
    pnas_v10.check_prompt_contract()
    if options.family in {"baseline", "baseline-remaining"}:
        raise ValueError("baseline families use the shared assigned-support runner")
    full_tasks = _all_tasks(options.family, options.model, options.condition, options.campaign_tag)
    task_cells = getattr(options, "task_cells", None)
    task_ids_file = getattr(options, "task_ids_file", None)
    if options.family in pnas_v10.SUPPLEMENT_DESIGNS:
        is_smoke = "smoke" in options.campaign_tag.split("-")
        if (task_ids_file is not None or (options.shard_index, options.shard_count) != (0, 1)
                or (is_smoke and (options.family != "other-models" or task_cells != "1:1"))
                or (not is_smoke and task_cells is not None)):
            raise ValueError("V10 supplements require the complete grid or the registered one-cell model smoke")
    if task_cells is not None and task_ids_file is not None:
        raise ValueError("select task cells or exact task IDs, not both")
    if task_ids_file is not None:
        from consensus_dynamics.pnas_v8_controls import read_task_ids_file
        selection = read_task_ids_file(task_ids_file)
        requested_ids = set(selection["task_ids"])
        if not requested_ids <= {task.task_id for task in full_tasks}:
            raise ValueError("exact task ID is outside the frozen local schedule")
        selected = tuple(task for task in full_tasks if task.task_id in requested_ids)
    elif task_cells is not None:
        if options.family not in ("memory", "caution-punishment", "format-baseline", "clues", "coordination-v2", "other-models") or (options.shard_index, options.shard_count) != (0, 1):
            raise ValueError("task-cell selection requires an unsharded registered memory, clue or caution-punishment schedule")
        selected = select_memory_task_cells(full_tasks, task_cells)
    else:
        selected = _selected_tasks(options.family, full_tasks, options.shard_index, options.shard_count)
    output_root = options.output_root.resolve() / options.model
    spec = VLLM_MODEL_SPECS[options.model]
    profile = serving_config_for_family(options.family, options.model)
    revision, checkpoint_hashes = _validate_snapshot(options.model_path)
    protocol_set = sorted({_protocol(task) for task in full_tasks})
    if len(protocol_set) != 1:
        raise ValueError("one local V10 campaign root must have exactly one protocol identifier")
    rules = rules_for_instruction_variant(
        INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
        prompt_version=PROMPT_VERSION_V10,
        prompt_condition=full_tasks[0].prompt_condition,
        population_size=full_tasks[0].population_size,
    )
    protocol = protocol_set[0]
    prompt_identity = {
        "prompt_condition": full_tasks[0].prompt_condition,
        "protocol_variant": full_tasks[0].design_id,
        "role_disclosure": full_tasks[0].role_disclosure,
        "role_disclosure_count": full_tasks[0].role_disclosure_count,
        "memory_condition": full_tasks[0].memory_condition,
        "population_size": full_tasks[0].population_size,
    }
    campaign_id = f"{pnas_v10.CAMPAIGN_FAMILY}-{options.family}-{options.condition or 'baseline'}-{options.campaign_tag}-{options.model}"
    campaign_id = re.sub(r"[^a-zA-Z0-9_.-]+", "-", campaign_id)
    task_rows = [
        {**task.identity(model_key=options.model, campaign_tag=options.campaign_tag, protocol=_protocol(task)),
         "task_sha256": _task_hash(task, options.model, options.campaign_tag),
         "output": str((_paths(task, output_root))[0].resolve()),
         "task_journal": str((_paths(task, output_root))[1].resolve())}
        for task in full_tasks
    ]
    definition = {
        "schema_version": "pnas_individual_v10_local_campaign_v1",
        "campaign_family": pnas_v10.CAMPAIGN_FAMILY,
        "family": options.family,
        "campaign_tag": options.campaign_tag,
        "campaign_id": campaign_id,
        "model_key": options.model,
        "model": spec.served_model,
        "objective": "individual",
        "prompt_version": PROMPT_VERSION_V10,
        "instruction_variant": INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
        "information_variant": INFORMATION_VARIANT_BASELINE,
        "condition": options.condition,
        "campaign_design": _design_for_family(options.family),
        "protocol": protocol,
        "prompt_rules_sha256": pnas_v10.fingerprint(rules),
        "source_instruction_sha256": pnas_v10.fingerprint(role_instructions(
            True, prompt_version=PROMPT_VERSION_V10,
            instruction_variant=INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
            **prompt_identity,
        )),
        "uninformed_instruction_sha256": pnas_v10.fingerprint(role_instructions(
            False, prompt_version=PROMPT_VERSION_V10,
            instruction_variant=INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
            **prompt_identity,
        )),
        "population_size": pnas_v10.family(options.family).population_size,
        "support_levels": sorted({task.support for task in full_tasks}),
        "seed_values": sorted({task.seed for task in full_tasks}),
        "num_rounds": pnas_v10.NUM_ROUNDS,
        "post_consensus_rounds": None,
        "task_count": len(full_tasks),
        "tasks": task_rows,
        "output_root": str(options.output_root.resolve()),
        "model_output_root": str(output_root),
        "checkpoint_revision": revision,
        "checkpoint_metadata_sha256": checkpoint_hashes,
        "serving_profile": asdict(profile),
        "sampling_profile": resolve_sampling(options.model, profile.sampling_mode).metadata(),
        "source_sha256": {name: sha256_file(REPOSITORY_ROOT / name) for name in SOURCE_FILES},
    }
    if options.family in pnas_v10.FIGURE5_MAIN_DESIGNS:
        contract = "consensus_dynamics/pnas_v10_figure5_contract.json"
        definition["source_sha256"][contract] = sha256_file(REPOSITORY_ROOT / contract)
    if options.family in pnas_v10.SUPPLEMENT_DESIGNS:
        for name in ("consensus_dynamics/pnas_v10_supplement_contract.json",
                     "consensus_dynamics/pnas_individual_v9.py"):
            definition["source_sha256"][name] = sha256_file(REPOSITORY_ROOT / name)
    if task_cells is not None:
        definition["task_cell_selection"] = {
            "cells": [f"{task.support}:{task.replicate}" for task in selected],
            "task_ids": [task.task_id for task in selected],
        }
    if task_ids_file is not None:
        definition["task_id_selection"] = selection
    definition["definition_sha256"] = sha256_json(definition)
    return definition, selected, output_root, revision


def _deadline(job_id: str) -> float | None:
    value = os.environ.get("SLURM_JOB_END_TIME")
    if value:
        return float(value)
    if job_id == "manual":
        return None
    output = subprocess.check_output(["scontrol", "show", "job", job_id, "--oneliner"], text=True)
    match = re.search(r"\bEndTime=(\S+)", output)
    if match is None or match[1] in {"Unknown", "N/A"}:
        raise ValueError("cannot determine the Slurm allocation deadline")
    from datetime import datetime
    return datetime.fromisoformat(match[1]).timestamp()


def _definition_on_disk(path: Path, definition: dict[str, Any]) -> None:
    lock_path = path.parent / ".definition.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            existing = load_artifact(path)
            if existing != definition:
                raise ValueError(f"frozen V10 campaign definition differs: {path}")
        else:
            atomic_json(path, definition)


def _run(options, definition, tasks: tuple[LocalTask, ...], output_root: Path, model_revision: str | None) -> int:
    if not tasks:
        raise ValueError("the selected V10 shard contains no tasks")
    job_id = options.job_id
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", job_id):
        raise ValueError("invalid job id")
    deadline = options.job_deadline_unix or _deadline(job_id)
    if deadline is None:
        raise ValueError("live V10 local runs require the Slurm allocation deadline")
    campaign_id = definition["campaign_id"]
    definition_sha = definition["definition_sha256"]
    manifest_path = output_root / "jobs" / f"{job_id}.json"
    output_root.mkdir(parents=True, exist_ok=True)
    _definition_on_disk(output_root / "definition.json", definition)
    if manifest_path.exists():
        raise ValueError(f"job manifest already exists: {manifest_path}")
    manifest = {
        "schema_version": "pnas_individual_v10_local_job_v1",
        "job_id": job_id,
        "campaign_id": campaign_id,
        "campaign_family": pnas_v10.CAMPAIGN_FAMILY,
        "family": options.family,
        "model_key": options.model,
        "shard_index": options.shard_index,
        "shard_count": options.shard_count,
        "task_ids": [task.task_id for task in tasks],
        "definition_sha256": definition_sha,
        "status": "running",
        "outcomes": [],
        "unattempted_cells": [],
    }
    if "task_cell_selection" in definition:
        manifest["task_cell_selection"] = definition["task_cell_selection"]
    atomic_json(manifest_path, manifest)
    stop = threading.Event()
    previous_handlers = {sig: signal.signal(sig, lambda *_: stop.set()) for sig in (signal.SIGTERM, signal.SIGUSR1)}
    outcome_lock = threading.Lock()
    observed: dict[int, dict[str, Any]] = {}
    longest_game = 0.0
    shared = shared_runner()
    runner_args = _runner_args(
        model_key=options.model, model_path=options.model_path,
        base_url=options.base_url, output_root=output_root,
        job_id=job_id, campaign_id=campaign_id, family=options.family,
        condition=options.condition,
    )
    sampling = resolve_sampling(options.model, "model_recommended")
    code_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT, text=True).strip()

    def play(task: LocalTask) -> dict[str, Any]:
        nonlocal longest_game
        artifact_path, journal_path = _paths(task, output_root)
        identity = task.identity(model_key=options.model, campaign_tag=options.campaign_tag, protocol=_protocol(task))
        if artifact_path.exists() or journal_path.exists():
            if artifact_path.is_file():
                try:
                    artifact = _validate_task_artifact(
                        artifact_path, task, model_key=options.model,
                        tag=options.campaign_tag, definition_sha256=definition_sha,
                        campaign_id=campaign_id, model_revision=model_revision,
                    )
                except (ValidationError, ValueError, KeyError, TypeError, OSError) as exc:
                    return {**identity, "status": "previously_attempted_invalid", "error": str(exc), "fatal": False}
                return {**identity, "status": "already_complete", "output": str(artifact_path), "summary": artifact["summary"], "fatal": False}
            return {**identity, "status": "previously_attempted", "task_journal": str(journal_path), "fatal": False}
        reserve = max(options.deadline_reserve_seconds, 1.5 * longest_game)
        if stop.is_set() or deadline - time.time() <= reserve:
            stop.set()
            return {**identity, "status": "unattempted", "fatal": True}
        try:
            atomic_json(journal_path, {
                **identity, "job_id": job_id, "started_at": shared.utc_now(),
                "status": "in_progress", "at_most_once": True,
            }, exclusive=True)
        except FileExistsError:
            return {**identity, "status": "previously_attempted", "task_journal": str(journal_path), "fatal": False}
        started = time.time()
        clients = {
            index: build_client(options.model, options.base_url, task.seed, index,
                                memory_condition=task.memory_condition)
            for index in range(task.population_size)
        }
        metadata = _execution_metadata(
            runner_args, task, campaign_id=campaign_id,
            tag=options.campaign_tag, model_key=options.model,
            definition_sha256=definition_sha, model_revision=model_revision,
            code_commit=code_commit,
        )
        print(f"start {task.task_id} seed={task.seed}", flush=True)
        try:
            result = run_stay_switch_experiment(
                clients[0], seed=task.seed, output_path=artifact_path,
                model=VLLM_MODEL_SPECS[options.model].served_model,
                max_cost_usd=1.0, num_rounds=pnas_v10.NUM_ROUNDS,
                reasoning_summary=None, post_consensus_rounds=None,
                initialization=INITIALIZATION_EXACT_CORRECT_SUPPORT,
                initial_correct_support=task.support,
                information_variant=INFORMATION_VARIANT_BASELINE,
                instruction_variant=INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
                prompt_version=PROMPT_VERSION_V10,
                prompt_condition=task.prompt_condition,
                protocol_variant=task.design_id,
                memory_condition=task.memory_condition,
                population_size=task.population_size,
                majority_follower_count=task.majority_follower_count,
                random_agent_count=task.random_agent_count,
                role_disclosure=task.role_disclosure,
                role_disclosure_count=task.role_disclosure_count,
                agent_clients=clients,
                max_output_tokens=VLLM_MODEL_SPECS[options.model].max_output_tokens,
                execution_metadata=metadata,
            )
            artifact = _validate_task_artifact(
                artifact_path, task, model_key=options.model,
                tag=options.campaign_tag, definition_sha256=definition_sha,
                campaign_id=campaign_id, model_revision=model_revision,
            )
            outcome = {**identity, "status": "complete", "output": str(artifact_path), "summary": artifact["summary"]}
            print(f"complete {task.task_id}", flush=True)
        except Exception as exc:
            if isinstance(exc, ExperimentError):
                healthy, detail = shared.check_vllm_server_health(options.base_url)
                fatal = not healthy
            else:
                healthy, detail = False, "campaign-level error; no further tasks scheduled"
                fatal = True
            if fatal:
                stop.set()
            outcome = {**identity, "status": "failed", "error_type": type(exc).__name__,
                       "error": str(exc), "server_healthy": healthy,
                       "server_health_detail": detail, "fatal": fatal}
            print(f"failed {task.task_id}: {type(exc).__name__}: {exc}; continuing={healthy and not fatal}", flush=True)
        elapsed = time.time() - started
        longest_game = max(longest_game, elapsed)
        outcome["elapsed_seconds"] = elapsed
        atomic_json(journal_path, {**outcome, "job_id": job_id, "finished_at": shared.utc_now(), "at_most_once": True})
        outcome["fatal"] = outcome.get("fatal", False)
        return outcome

    def completed(index: int, outcome: dict[str, Any]) -> None:
        with outcome_lock:
            observed[index] = outcome
            manifest["outcomes"] = [observed[item] for item in sorted(observed)]
            atomic_json(manifest_path, manifest)

    fatal = False
    try:
        fatal = shared.run_bounded_tasks(
            tasks, max_parallel_tasks=serving_config_for_family(options.family, options.model).parallel_games,
            run_task=play, on_complete=completed,
            is_fatal=lambda outcome: bool(outcome.get("fatal")),
        )
        outcomes = manifest["outcomes"]
        manifest["unattempted_cells"] = [
            task.task_id for index, task in enumerate(tasks)
            if index not in observed
        ]
        incomplete = [
            row for row in outcomes
            if row.get("status") not in {"complete", "already_complete"}
        ]
        manifest.update(
            status="complete" if not incomplete and not manifest["unattempted_cells"] else "incomplete",
            fatal_error=fatal,
            finished_at=shared.utc_now(),
        )
        atomic_json(manifest_path, manifest)
        return 0 if manifest["status"] == "complete" else 1
    except BaseException as exc:
        manifest.update(status="campaign_error", error_type=type(exc).__name__, error=str(exc), finished_at=shared.utc_now())
        atomic_json(manifest_path, manifest)
        raise
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=sorted(LOCAL_FAMILIES))
    parser.add_argument("--model", required=True)
    parser.add_argument("--condition", "--treatment", dest="condition")
    parser.add_argument("--output-root", type=Path, required=True,
                        help="campaign parent directory; model-key directory is appended")
    parser.add_argument("--campaign-tag", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--job-id", default=os.environ.get("SLURM_JOB_ID", "manual"))
    parser.add_argument("--model-path", "--checkpoint", dest="model_path", type=Path)
    parser.add_argument("--parent-manifest", type=Path)
    parser.add_argument("--task-ids-file", type=Path, help="fresh recovery root: exact native-audited failed/missing task IDs")
    parser.add_argument("--task-cells", help="memory, clue or caution-punishment recovery: registered support:replicate pairs")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--job-deadline-unix", type=float)
    parser.add_argument("--deadline-reserve-seconds", type=float, default=1800.0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true", dest="preflight")
    mode.add_argument("--run", action="store_false", dest="preflight")
    parser.set_defaults(preflight=True)
    return parser


def verify_figure5_admission(path: Path, definition: dict[str, Any], tasks: tuple[LocalTask, ...]) -> None:
    approval = json.loads(path.read_text())
    plan_path = Path(approval["plan"]["path"])
    if (approval.get("approved") is not True or approval["plan"]["sha256"] != sha256_file(plan_path)
            or definition["campaign_tag"] != pnas_v10.FIGURE5_MAIN_TAG
            or definition["family"] not in pnas_v10.FIGURE5_FAMILIES):
        raise ValueError("V10 Figure 5 approval or plan differs")
    plan = json.loads(plan_path.read_text())
    root = definition["model_output_root"]
    shard = plan["jobs"].get(root)
    if (shard is None or shard["definition_sha256"] != definition["definition_sha256"]
            or shard["task_ids"] != [t.task_id for t in tasks]):
        raise ValueError("V10 Figure 5 shard differs from the approved missing-game selection")
    # Limit the startup check to the immutable selection and coverage proofs.
    for reference in plan["inputs"]:
        if sha256_file(Path(reference["path"])) != reference["sha256"]:
            raise ValueError(f"V10 Figure 5 coverage proof changed: {reference['path']}")


def main(argv: list[str] | None = None) -> int:
    options = _parser().parse_args(argv)
    options.base_url = _validate_loopback_base_url(options.base_url)
    if options.model_path is None:
        options.model_path = _default_model_path(options.model)
    if options.deadline_reserve_seconds < 1800 or not options.deadline_reserve_seconds < float("inf"):
        raise ValueError("deadline reserve must be finite and at least 1,800 seconds")
    definition, selected_tasks, output_root, model_revision = build_plan(options)
    main_figure5 = (options.campaign_tag == pnas_v10.FIGURE5_MAIN_TAG
                    or options.family in pnas_v10.FIGURE5_MAIN_DESIGNS)
    approval = os.environ.get("AMOS_PNAS_V10_FIGURE5_APPROVAL")
    if main_figure5 and (approval or options.task_ids_file):
        if not approval or options.task_ids_file is None:
            raise ValueError("V10 Figure 5 requires the approved exact missing-game plan")
        verify_figure5_admission(Path(approval), definition, selected_tasks)
    if options.preflight and (main_figure5 or options.family in pnas_v10.SUPPLEMENT_DESIGNS):
        _runner_args(model_key=options.model, model_path=options.model_path,
                     base_url=options.base_url, output_root=output_root, job_id=options.job_id,
                     campaign_id=definition["campaign_id"], family=options.family,
                     condition=options.condition)
    selected_shard = {
        "index": options.shard_index,
        "count": options.shard_count,
        "task_ids": [task.task_id for task in selected_tasks],
        "assignment": "registered composition-balanced shards or frozen task ordinal modulo shard count",
    }
    print(json.dumps({
        "mode": "preflight" if options.preflight else "live",
        "campaign_id": definition["campaign_id"],
        "family": options.family,
        "model": options.model,
        "condition": options.condition,
        "campaign_design": definition["campaign_design"],
        "protocol": definition["protocol"],
        "full_task_count": definition["task_count"],
        "selected_task_count": len(selected_tasks),
        "shard": selected_shard,
        "serving_profile": definition["serving_profile"],
        "output_root": str(output_root),
        "definition_sha256": definition["definition_sha256"],
        "write_free": bool(options.preflight),
        "no_model_start": True,
    }, indent=2, sort_keys=True), flush=True)
    if options.preflight:
        return 0
    if not os.environ.get("SLURM_JOB_ID") or options.job_id != os.environ.get("SLURM_JOB_ID"):
        raise ValueError("live local V10 campaigns must run inside their allocated Slurm job")
    profile = serving_config_for_family(options.family, options.model)
    if (os.environ.get("AMOS_PNAS_V10_DRIVER") != "local"
            or os.environ.get("AMOS_SERVING_PROFILE") != profile.profile_id
            or os.environ.get("MAX_PARALLEL_GAMES") != str(profile.parallel_games)
            or os.environ.get("MAX_NUM_SEQS") != "10"
            or os.environ.get("AMOS_VLLM_EXECUTION_MODE") != "compiled"):
        raise ValueError("live local V10 execution must use its registered shared-launcher serving profile")
    if (options.task_cells is not None or options.task_ids_file is not None) and not main_figure5 and not (options.family=="other-models" and "smoke" in options.campaign_tag.split("-")):
        from .pnas_v10_policy import require_recovery_selection
        require_recovery_selection(os.environ.get("AMOS_PNAS_V10_RECOVERY_RECEIPT"),ledger_path=os.environ.get("AMOS_PNAS_V10_WAVE_LEDGER"),campaign_root=output_root,selected_ids=[task.task_id for task in selected_tasks],logical_campaign=f"{options.family}/{options.model}/{options.condition or 'baseline'}")
    healthy, detail = shared_runner().check_vllm_server_health(options.base_url)
    if not healthy:
        raise RuntimeError(f"shared vLLM server is unavailable: {detail}")
    _validate_live_server(options.base_url, options.model)
    return _run(options, definition, selected_tasks, output_root, model_revision)


if __name__ == "__main__":
    raise SystemExit(main())
