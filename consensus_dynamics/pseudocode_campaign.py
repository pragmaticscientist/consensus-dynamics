"""Manifest, at-most-once collection, validation, and saved-response reporting."""

from __future__ import annotations

import base64
import collections
import copy
import csv
import datetime as dt
import fcntl
import hashlib
import io
import json
import math
import os
import platform
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.parse import urlsplit

from . import pseudocode as design
from .core import ExperimentError
from .paths import REPOSITORY_ROOT
from .pseudocode_transport import (
    ProtocolResponse, check_vllm_server_health, parse_response, validate_endpoint,
)
from .storage import temporary_sibling


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def implementation_provenance(
    *, prompt_version: str = "v2", serving_profile: str | None = None,
    prompt_condition: str | None = None,
    elicitation_condition: str | None = None,
    elicitation_recovery: bool = False,
    elicitation_api_recovery: bool = False,
) -> dict[str, Any]:
    design.experiment_id(
        prompt_version=prompt_version, prompt_condition=prompt_condition,
        elicitation_condition=elicitation_condition,
    )
    paths = (
        "consensus_dynamics/pseudocode.py", "consensus_dynamics/pseudocode_transport.py",
        "consensus_dynamics/pseudocode_campaign.py", "consensus_dynamics/experiment.py",
        "consensus_dynamics/open_weight_sampling.py", "consensus_dynamics/core.py",
        *([
            "consensus_dynamics/open_weight_campaign.py"
        ] if serving_profile is not None else []),
        "consensus_dynamics/pseudocode_cli.py",
        f"scripts/experiments/other/run_{prompt_version}_one_shoot_pseudocode.py",
    )
    if prompt_condition is not None:
        paths += ("consensus_dynamics/prompt_ablations.py",)
    if elicitation_condition is not None:
        paths += ("scripts/experiments/other/run_v2_offline_elicitation_controls.py",)
    if elicitation_recovery or elicitation_api_recovery:
        paths += (
            "consensus_dynamics/pseudocode_recovery.py",
            "vllm/offline_elicitation_controls.sh",
            "vllm/submit_v2_offline_pseudocode_recovery_v1.sh",
        )
    if elicitation_api_recovery:
        paths += (
            "consensus_dynamics/luna_pseudocode_recovery.py",
            "scripts/experiments/pipelines/submit_v2_offline_luna_pseudocode_recovery_v1.sh",
            "scripts/experiments/pipelines/run_v2_offline_luna_pseudocode_recovery_v1.sbatch",
        )
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT, check=True,
            text=True, capture_output=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {
        "git_commit": commit, "python_version": platform.python_version(),
        "source_sha256": {path: file_sha256(REPOSITORY_ROOT / path) for path in paths},
    }


def _selection(values: Sequence[Any], allowed: Sequence[Any], name: str) -> list[Any]:
    if not values or len(set(values)) != len(values) or any(value not in allowed for value in values):
        raise ValueError(f"invalid or duplicate {name}")
    return [value for value in allowed if value in values]


def campaign_definition(
    *, campaign_tag: str, models: Sequence[str], objectives: Sequence[str], replicates: int,
    attempts: Sequence[int] | None = None, endpoints: dict[str, str] | None = None,
    model_revisions: dict[str, str] | None = None,
    prompt_version: str = "v2",
    prompt_condition: str | None = None,
    serving_profile: str | None = None,
    seed_namespace: str | None = None,
    elicitation_condition: str | None = None,
    elicitation_recovery: bool = False,
    elicitation_api_recovery: bool = False,
    recovery_source_inventory: str | Path | None = None,
) -> dict[str, Any]:
    identifier = design.experiment_id(
        prompt_version=prompt_version, prompt_condition=prompt_condition,
        elicitation_condition=elicitation_condition,
    )
    resolved_seed_namespace = design.resolve_seed_namespace(
        prompt_version, seed_namespace
    )
    if serving_profile is not None and (
        serving_profile != "open_weight_comparison_h100_compiled_v1"
        or prompt_version not in {"v2", "v3", "v4", "v5"}
    ):
        raise ValueError("the open-weight serving profile requires pseudocode v2/v3/v4/v5")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", campaign_tag):
        raise ValueError("campaign tag must be a simple 1..64 character filesystem label")
    if type(replicates) is not int or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    selected_models = _selection(models, tuple(design.MODELS), "models")
    if elicitation_recovery and elicitation_api_recovery:
        raise ValueError("local and API elicitation recovery profiles are mutually exclusive")
    if elicitation_condition == "online_cumulative_budget":
        ineligible = [
            key for key in selected_models
            if key not in design.ONLINE_CUMULATIVE_BUDGET_MODEL_KEYS
        ]
        if ineligible:
            raise ValueError(
                "online_cumulative_budget is restricted to the registered "
                "thinking-enabled open-weight models with a 2,048-token budget; "
                f"ineligible models: {', '.join(ineligible)}"
            )
        if (
            prompt_version != "v2"
            or resolved_seed_namespace != "v2"
            or serving_profile != design.OPEN_WEIGHT_COMPARISON_SERVING_PROFILE
            or elicitation_recovery
            or elicitation_api_recovery
        ):
            raise ValueError(
                "online_cumulative_budget requires the frozen local V2 H100 "
                "compiled profile and cannot use recovery settings"
            )
    if elicitation_recovery and (
        elicitation_condition is None
        or prompt_version != "v2"
        or resolved_seed_namespace != "v2"
        or serving_profile != design.OPEN_WEIGHT_COMPARISON_SERVING_PROFILE
        or any(key in design.API_MODELS for key in selected_models)
        or recovery_source_inventory is None
    ):
        raise ValueError(
            "extended-cap recovery requires one local V2 offline condition, the registered serving profile, and its source inventory"
        )
    if elicitation_api_recovery and (
        elicitation_condition is None
        or prompt_version != "v2"
        or resolved_seed_namespace != "v2"
        or serving_profile is not None
        or len(selected_models) != 1
        or selected_models[0] not in {"luna", "gpt-6-luna"}
        or recovery_source_inventory is None
    ):
        raise ValueError(
            "extended API recovery requires one V2 Luna condition, its source inventory, and no local serving profile"
        )
    if elicitation_condition is not None:
        ineligible = [
            key for key in selected_models
            if key not in design.OFFLINE_ELICITATION_CONTROL_MODEL_KEYS
        ]
        if ineligible:
            raise ValueError(
                "offline elicitation controls are registered only for the 21-model "
                "open-weight cohort and GPT-5.6/GPT-6 Luna; "
                f"ineligible models: {', '.join(ineligible)}"
            )
    if elicitation_condition == "increased_budget":
        incompatible = [
            key for key in selected_models
            if key not in design.API_MODELS
            and not design.VLLM_MODEL_SPECS[key].thinking
        ]
        if incompatible:
            raise ValueError(
                "the increased-budget condition applies only to thinking-enabled models; "
                f"ineligible models: {', '.join(incompatible)}"
            )
    selected_objectives = _selection(objectives, design.OBJECTIVES, "objectives")
    if (elicitation_recovery or elicitation_api_recovery) and (
        len(selected_models) != 1 or len(selected_objectives) != 1
    ):
        raise ValueError("extended-cap recovery must select exactly one model and objective per isolated root")
    selected_attempts = _selection(
        list(range(1, replicates + 1)) if attempts is None else attempts,
        range(1, replicates + 1), "attempts",
    )
    if any(type(value) is not int for value in selected_attempts):
        raise ValueError("attempts must be integers")
    endpoints = dict(endpoints or {})
    model_revisions = dict(model_revisions or {})
    open_models = [key for key in selected_models if key not in design.API_MODELS]
    if resolved_seed_namespace != prompt_version and any(
        key in design.API_MODELS for key in selected_models
    ):
        raise ValueError("paired pseudocode seed namespaces are supported only for open-weight models")
    if serving_profile is not None and any(key in design.API_MODELS for key in selected_models):
        raise ValueError("the open-weight serving profile cannot select API models")
    if set(endpoints) - set(open_models) or set(model_revisions) - set(open_models):
        raise ValueError("endpoints and revisions must name selected open-weight models")
    endpoints = {key: validate_endpoint(value) for key, value in endpoints.items()}
    if any(type(value) is not str or not value.strip() for value in model_revisions.values()):
        raise ValueError("model revisions must be nonempty checkpoint identifiers")
    prompts = {objective: design.prompt_record(
        objective, prompt_version=prompt_version,
        prompt_condition=prompt_condition,
        elicitation_condition=elicitation_condition,
    )
               for objective in selected_objectives}
    settings = {
        key: design.generation_settings(
            key,
            prompt_version=prompt_version,
            serving_profile=serving_profile,
            seed_namespace=seed_namespace,
            elicitation_condition=elicitation_condition,
            elicitation_recovery=elicitation_recovery,
            elicitation_api_recovery=elicitation_api_recovery,
        )
        for key in selected_models
    }
    tasks = []
    for model_key in selected_models:
        for objective in selected_objectives:
            pair = prompts[objective]
            for attempt in selected_attempts:
                seed = None if model_key in design.API_MODELS else design.sampling_seed(
                    model_key,
                    objective,
                    attempt,
                    prompt_version=prompt_version,
                    seed_namespace=seed_namespace,
                )
                payload = design.request_payload(
                    model_key, pair["instructions"], pair["prompt"], seed=seed,
                    serving_profile=serving_profile, prompt_version=prompt_version,
                    elicitation_condition=elicitation_condition,
                    elicitation_recovery=elicitation_recovery,
                    elicitation_api_recovery=elicitation_api_recovery,
                )
                task_id = f"{model_key}/{objective}/attempt-{attempt:02d}"
                tasks.append({
                    "id": task_id, "model_key": model_key, "objective": objective,
                    "attempt": attempt, "seed": seed, "request": payload,
                    "request_sha256": design.fingerprint(payload),
                    "reserved_cost_usd": design.cost_reservation(model_key, payload),
                    "artifact": f"responses/{task_id}.json",
                })
    definition = {
        "experiment_id": identifier, "campaign_tag": campaign_tag,
        "selection": {"models": selected_models, "objectives": selected_objectives,
                      "replicates": replicates, "attempts": selected_attempts},
        "prompts": prompts, "settings": settings,
        "endpoints": endpoints, "declared_model_revisions": model_revisions,
        "pricing": design.pricing_snapshot(selected_models), "tasks": tasks,
    }
    if serving_profile is not None:
        definition["serving_profile"] = serving_profile
    if prompt_condition is not None:
        definition["prompt_condition"] = prompt_condition
    if elicitation_condition is not None:
        definition["elicitation_condition"] = elicitation_condition
        if elicitation_recovery or elicitation_api_recovery:
            source_path = Path(recovery_source_inventory).resolve()
            validated_source = validate_recovery_source_inventory(
                source_path, allow_api=elicitation_api_recovery
            )
            source_manifest = validated_source["manifest"]
            source_definition = validated_source["definition"]
            source_inventory = validated_source["inventory"]
            expected_source_profile = design.ELICITATION_REASONING_PROFILE_ID
            if (
                source_definition.get("elicitation_condition") != elicitation_condition
                or source_definition.get("serving_profile") != serving_profile
                or source_definition.get("elicitation_profile", {}).get("id")
                != expected_source_profile
                or source_definition.get("selection", {}).get("models") != selected_models
                or source_inventory.get("definition_sha256")
                != source_manifest.get("definition_sha256")
            ):
                raise ValueError("recovery source inventory does not match the registered original campaign")
            source_rows = validated_source["truncated_rows"]
            source_task_map = {
                source_task["id"]: source_task
                for source_task in source_definition["tasks"]
            }
            expected_settings = copy.deepcopy(source_definition["settings"][selected_models[0]])
            expected_settings["max_output_tokens"] = design.ELICITATION_RECOVERY_TOTAL_COMPLETION_CAP
            expected_settings["elicitation_profile"] = (
                design.ELICITATION_API_RECOVERY_PROFILE_ID
                if elicitation_api_recovery
                else design.ELICITATION_RECOVERY_PROFILE_ID
            )
            if settings[selected_models[0]] != expected_settings:
                raise ValueError("recovery changed settings beyond the registered total completion cap")
            source_tasks = {}
            for task in tasks:
                row = source_rows.get(task["id"])
                original_task = source_task_map.get(task["id"])
                original_request = (
                    copy.deepcopy(original_task["request"])
                    if original_task is not None else None
                )
                if original_request is not None:
                    cap_field = "max_output_tokens" if elicitation_api_recovery else "max_completion_tokens"
                    original_request[cap_field] = design.ELICITATION_RECOVERY_TOTAL_COMPLETION_CAP
                if (
                    row is None
                    or original_task is None
                    or original_task["seed"] != task["seed"]
                    or original_request != task["request"]
                    or row.get("status") != "truncated"
                    or row.get("provider_status") != ("incomplete" if elicitation_api_recovery else "length")
                    or row.get("output_tokens") != design.ELICITATION_TOTAL_COMPLETION_CAP
                    or row.get("seed") != task["seed"]
                    or not row.get("artifact_sha256")
                ):
                    raise ValueError(f"selected recovery task is not the matching original truncation: {task['id']}")
                source_tasks[task["id"]] = {
                    "seed": row["seed"], "artifact": row.get("artifact"),
                    "artifact_sha256": row["artifact_sha256"],
                    "provider_status": row["provider_status"],
                    "output_tokens": row["output_tokens"],
                }
            definition["elicitation_recovery"] = elicitation_recovery
            if elicitation_api_recovery:
                definition["elicitation_api_recovery"] = True
            definition["recovery_source"] = {
                "inventory_path": str(source_path),
                "inventory_sha256": file_sha256(source_path),
                "manifest_sha256": file_sha256(source_path.with_name("manifest.json")),
                "definition_sha256": source_manifest["definition_sha256"],
                "campaign_tag": source_definition["campaign_tag"],
                "profile_id": source_definition["elicitation_profile"]["id"],
                "tasks": source_tasks,
            }
            definition["elicitation_profile"] = {
                "id": (
                    design.ELICITATION_API_RECOVERY_PROFILE_ID
                    if elicitation_api_recovery
                    else design.ELICITATION_RECOVERY_PROFILE_ID
                ),
                **(
                    {
                        "api_reasoning_effort": "high",
                        "api_total_completion_cap": design.ELICITATION_RECOVERY_TOTAL_COMPLETION_CAP,
                        "api_completion_cap_includes_reasoning": True,
                    }
                    if elicitation_api_recovery
                    else {
                        "local_thinking_token_budget": design.ELICITATION_THINKING_TOKEN_BUDGET,
                        "local_total_completion_cap": design.ELICITATION_RECOVERY_TOTAL_COMPLETION_CAP,
                        "api_settings": "unchanged; excluded from this recovery",
                    }
                ),
            }
        elif elicitation_condition == "online_cumulative_budget":
            definition["elicitation_profile"] = {
                "id": design.ONLINE_CUMULATIVE_REASONING_PROFILE_ID,
                "local_thinking_token_budget": (
                    design.ONLINE_CUMULATIVE_THINKING_TOKEN_BUDGET
                ),
                "local_total_completion_cap": (
                    design.ONLINE_CUMULATIVE_TOTAL_COMPLETION_CAP
                ),
                "budget_basis": "14 online decision rounds x 2,048 tokens per round",
                "final_output_headroom_tokens": 4096,
                "api_settings": "excluded; local open-weight models only",
            }
        else:
            definition["elicitation_profile"] = {
                "id": design.ELICITATION_REASONING_PROFILE_ID,
                "local_thinking_token_budget": design.ELICITATION_THINKING_TOKEN_BUDGET,
                "local_total_completion_cap": design.ELICITATION_TOTAL_COMPLETION_CAP,
                "api_reasoning_effort": "high",
                "api_total_completion_cap": design.ELICITATION_TOTAL_COMPLETION_CAP,
                "api_completion_cap_includes_reasoning": True,
            }
    if resolved_seed_namespace != prompt_version:
        definition["seed_namespace"] = resolved_seed_namespace
    return definition


def definitions_match_for_resume(saved: dict[str, Any], requested: dict[str, Any]) -> bool:
    """Accept the original v2 definition when only transport provenance was added.

    Older manifests did not record ``settings[model].instruction_transport``
    and used a job-specific port for their loopback vLLM URL. They remain
    resumable only when every other definition field, including serialized
    request tasks and checkpoint revisions, is identical. This deliberately
    rejects legacy Gemma 2 requests whose system/user message layout differs.
    """

    if saved == requested:
        return True
    if type(saved) is not dict or type(requested) is not dict:
        return False
    try:
        normalized = copy.deepcopy(requested)
        for model_key, old_endpoint in saved["endpoints"].items():
            new_endpoint = normalized["endpoints"][model_key]
            if old_endpoint == new_endpoint:
                continue
            old_url = urlsplit(old_endpoint)
            new_url = urlsplit(new_endpoint)
            loopback_hosts = {"127.0.0.1", "localhost", "::1"}
            if (
                old_url.scheme == new_url.scheme
                and old_url.hostname == new_url.hostname
                and old_url.hostname in loopback_hosts
                and old_url.path == new_url.path
                and old_url.query == new_url.query == ""
                and old_url.fragment == new_url.fragment == ""
                and old_url.username is None
                and new_url.username is None
            ):
                normalized["endpoints"][model_key] = old_endpoint
        for model_key in saved["selection"]["models"]:
            old_settings = saved["settings"][model_key]
            new_settings = normalized["settings"][model_key]
            if (
                "instruction_transport" not in old_settings
                and "instruction_transport" in new_settings
            ):
                if new_settings["instruction_transport"] != design.INSTRUCTION_TRANSPORT_SYSTEM_MESSAGE:
                    return False
                del new_settings["instruction_transport"]
        return saved == normalized
    except (KeyError, TypeError):
        return False


def validate_definition(definition: dict[str, Any]) -> dict[str, Any]:
    try:
        expected = campaign_definition(
            campaign_tag=definition["campaign_tag"], **definition["selection"],
            endpoints=definition["endpoints"], model_revisions=definition["declared_model_revisions"],
            prompt_version=design.prompt_version_for_experiment(definition["experiment_id"]),
            prompt_condition=definition.get("prompt_condition"),
            serving_profile=definition.get("serving_profile"),
            seed_namespace=definition.get("seed_namespace"),
            elicitation_condition=definition.get("elicitation_condition"),
            elicitation_recovery=definition.get("elicitation_recovery", False),
            elicitation_api_recovery=definition.get("elicitation_api_recovery", False),
            recovery_source_inventory=(
                definition.get("recovery_source", {}).get("inventory_path")
                if definition.get("elicitation_recovery") or definition.get("elicitation_api_recovery") else None
            ),
        )
        if not definitions_match_for_resume(definition, expected):
            raise ValueError("definition does not match the frozen experiment definition")
        return definition
    except (KeyError, TypeError) as exc:
        raise ValueError("malformed pseudocode definition") from exc


def validate_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    try:
        definition = validate_definition(manifest["definition"])
        if manifest["definition_sha256"] != design.fingerprint(definition):
            raise ValueError("manifest does not match the frozen experiment definition")
        if not manifest.get("created_at") or not manifest.get("implementation"):
            raise ValueError("manifest has no creation provenance")
        if "stop_events" in manifest and type(manifest["stop_events"]) is not list:
            raise ValueError("manifest has malformed collection stop events")
        return definition
    except (KeyError, TypeError) as exc:
        raise ValueError("malformed pseudocode manifest") from exc


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_sibling(path)
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def exclusive_json(path: Path, value: Any) -> None:
    """An incomplete journal still prevents a second send after a crash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(_json(value))
        handle.flush()
        os.fsync(handle.fileno())
    # Persist the directory entry as well as the file before issuing a request.
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f"invalid JSON artifact: {path}") from exc
    if type(value) is not dict:
        raise ValueError(f"expected object artifact: {path}")
    return value


def journal_path(root: Path, task: dict[str, Any]) -> Path:
    return (root / task["artifact"]).with_suffix(".started.json")


def validate_journal(record: dict[str, Any], task: dict[str, Any], manifest: dict[str, Any]) -> None:
    identifier = manifest["definition"]["experiment_id"]
    # Standalone journal/artifact validation also rejects unregistered versions.
    design.prompt_version_for_experiment(identifier)
    expected = {
        "experiment_id": identifier, "definition_sha256": manifest["definition_sha256"],
        "task_id": task["id"], "request_sha256": task["request_sha256"],
        "reserved_cost_usd": task["reserved_cost_usd"],
    }
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError(f"journal does not match task {task['id']}")
    if not record.get("started_at") or not record.get("implementation"):
        raise ValueError("journal has no execution provenance")


def budget_charge(task: dict[str, Any], response: ProtocolResponse) -> float:
    estimate = design.estimated_cost(task["model_key"], response.usage)
    return task["reserved_cost_usd"] if estimate is None else estimate


def validate_artifact(
    artifact: dict[str, Any], task: dict[str, Any], manifest: dict[str, Any], journal: dict[str, Any],
) -> ProtocolResponse:
    validate_journal(journal, task, manifest)
    expected = {
        "experiment_id": manifest["definition"]["experiment_id"], "definition_sha256": manifest["definition_sha256"],
        "task_id": task["id"], "request": task["request"],
        "request_sha256": task["request_sha256"], "journal_sha256": design.fingerprint(journal),
    }
    if any(artifact.get(key) != value for key, value in expected.items()):
        raise ValueError(f"artifact does not match task {task['id']}")
    try:
        response = artifact["response"]
        body = base64.b64decode(response["response_body_base64"], validate=True)
        backend = manifest["definition"]["settings"][task["model_key"]]["transport"]
        cap_field = "max_output_tokens" if backend == "responses" else "max_completion_tokens"
        parsed = parse_response(
            body, backend=backend,
            expected_model=design.MODELS[task["model_key"]],
            http_status=response["http_status"], transport_error=response["transport_error"],
            credential_redacted=response["credential_redacted"],
            # Match the live parser's cap, including model-specific and control caps.
            max_output_tokens=task["request"][cap_field],
        )
        if parsed.as_dict() != response:
            raise ValueError("response fields or raw body hash were modified")
        if artifact["estimated_cost_usd"] != design.estimated_cost(task["model_key"], parsed.usage):
            raise ValueError("incorrect cost estimate")
        if artifact["budget_charge_usd"] != budget_charge(task, parsed):
            raise ValueError("incorrect budget accounting")
        if artifact.get("provider_reported_cost_usd") is not None:
            raise ValueError("these transports do not supply provider billing totals")
        elapsed = artifact["elapsed_seconds"]
        if type(elapsed) not in (float, int) or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("invalid elapsed time")
        if not artifact.get("finished_at"):
            raise ValueError("missing completion timestamp")
        return parsed
    except (KeyError, TypeError) as exc:
        raise ValueError("malformed pseudocode response artifact") from exc


def validate_recovery_source_inventory(
    inventory_path: Path, *, allow_api: bool = False,
) -> dict[str, Any]:
    """Validate original source manifests and bytes for V2 cap-truncated cells."""
    inventory_path = inventory_path.resolve()
    root = inventory_path.parent
    manifest_path = root / "manifest.json"
    if not inventory_path.is_file() or not manifest_path.is_file():
        raise ValueError(f"recovery source inventory or manifest is missing: {inventory_path}")
    inventory = load_json(inventory_path)
    manifest = load_json(manifest_path)
    definition = validate_manifest(manifest)
    condition = definition.get("elicitation_condition")
    selection = definition.get("selection", {})
    models = selection.get("models", [])
    is_api = bool(models and models[0] in design.API_MODELS)
    if (
        definition.get("experiment_id") != design.OFFLINE_ELICITATION_CONTROLS_EXPERIMENT_ID
        or condition not in design.ELICITATION_CONDITIONS
        or len(models) != 1
        or is_api != allow_api
        or (allow_api and models[0] not in {"luna", "gpt-6-luna"})
        or design.prompt_version_for_experiment(definition["experiment_id"]) != "v2"
        or definition.get("serving_profile") != (
            None if allow_api else design.OPEN_WEIGHT_COMPARISON_SERVING_PROFILE
        )
        or definition.get("elicitation_profile", {}).get("id")
        != design.ELICITATION_REASONING_PROFILE_ID
        or inventory.get("experiment_id") != design.OFFLINE_ELICITATION_CONTROLS_EXPERIMENT_ID
        or inventory.get("definition_sha256") != manifest.get("definition_sha256")
    ):
        raise ValueError(f"recovery source is not a registered local V2 control campaign: {inventory_path}")

    tasks = {task["id"]: task for task in definition["tasks"]}
    rows = inventory.get("rows")
    if type(rows) is not list or len(rows) != len(tasks):
        raise ValueError(f"recovery source inventory does not cover its frozen task schedule: {inventory_path}")
    truncated_rows: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    for row in rows:
        task_id = row.get("task_id")
        task = tasks.get(task_id)
        if (
            task is None
            or task_id in seen
            or row.get("condition") != condition
            or row.get("model") != models[0]
            or row.get("objective") != task["objective"]
            or row.get("attempt") != task["attempt"]
            or row.get("seed") != task["seed"]
            or task["seed"] != (
                None if is_api else design.sampling_seed(
                    task["model_key"], task["objective"], task["attempt"], prompt_version="v2",
                )
            )
        ):
            raise ValueError(f"recovery source row does not match its frozen task: {task_id}")
        seen.add(task_id)
        if row.get("status") != "truncated":
            continue
        if (
            row.get("provider_status") != ("incomplete" if is_api else "length")
            or row.get("output_tokens") != design.ELICITATION_TOTAL_COMPLETION_CAP
            or row.get("artifact") != task["artifact"]
            or not isinstance(row.get("artifact_sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", row["artifact_sha256"])
        ):
            raise ValueError(f"recovery source is not a cap-truncated response: {task_id}")
        relative_artifact = Path(row["artifact"])
        if relative_artifact.is_absolute() or ".." in relative_artifact.parts:
            raise ValueError(f"recovery source artifact path is unsafe: {task_id}")
        artifact_path = (root / relative_artifact).resolve()
        if (
            not artifact_path.is_relative_to(root)
            or not artifact_path.is_file()
            or file_sha256(artifact_path) != row["artifact_sha256"]
        ):
            raise ValueError(f"recovery source artifact is missing or has changed: {task_id}")
        started_path = journal_path(root, task)
        if not started_path.is_file():
            raise ValueError(f"recovery source journal is missing: {task_id}")
        response = validate_artifact(
            load_json(artifact_path), task, manifest, load_json(started_path),
        )
        if (
            response.status != "truncated"
            or response.provider_status != ("incomplete" if is_api else "length")
            or response.usage is None
            or response.usage.get("output_tokens") != design.ELICITATION_TOTAL_COMPLETION_CAP
            or row.get("http_status") != response.http_status
        ):
            raise ValueError(f"recovery source response is not the matching original truncation: {task_id}")
        truncated_rows[task_id] = row
    if seen != set(tasks):
        raise ValueError(f"recovery source has no complete, verified task schedule: {inventory_path}")
    if inventory.get("counts", {}).get("truncated", 0) != len(truncated_rows):
        raise ValueError(f"recovery source truncation count does not match its rows: {inventory_path}")
    return {
        "manifest": manifest,
        "definition": definition,
        "inventory": inventory,
        "truncated_rows": truncated_rows,
    }


def inspect_campaign(root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    definition = validate_manifest(manifest)
    rows = []
    counts: collections.Counter[str] = collections.Counter()
    for task in definition["tasks"]:
        path = root / task["artifact"]
        started = journal_path(root, task)
        row = {"task_id": task["id"], "model": task["model_key"], "objective": task["objective"],
               "attempt": task["attempt"], "status": "not_attempted", "estimated_cost_usd": None,
               "budget_charge_usd": 0.0, "artifact": None, "artifact_sha256": None}
        if definition.get("elicitation_condition") is not None:
            row.update(
                condition=definition["elicitation_condition"],
                seed=task.get("seed"), provider_status=None, http_status=None,
                output_tokens=None, reasoning_tokens=None, failure_detail=None,
            )
        if path.exists() and not started.exists():
            raise ValueError(f"response without a request journal: {path}")
        if started.exists():
            journal = load_json(started)
            validate_journal(journal, task, manifest)
            row.update(status="uncertain", budget_charge_usd=task["reserved_cost_usd"])
            if path.exists():
                artifact = load_json(path)
                response = validate_artifact(artifact, task, manifest, journal)
                row.update(status=response.status, estimated_cost_usd=artifact["estimated_cost_usd"],
                           budget_charge_usd=artifact["budget_charge_usd"], artifact=task["artifact"],
                           artifact_sha256=file_sha256(path))
                if definition.get("elicitation_condition") is not None:
                    saved_response = artifact["response"]
                    usage = saved_response.get("usage") or {}
                    detail = list(saved_response.get("validation_errors") or [])
                    if saved_response.get("transport_error"):
                        detail.append(saved_response["transport_error"])
                    row.update(
                        provider_status=saved_response.get("provider_status"),
                        http_status=saved_response.get("http_status"),
                        output_tokens=usage.get("output_tokens"),
                        reasoning_tokens=usage.get("reasoning_tokens"),
                        failure_detail="; ".join(detail) or None,
                    )
            if definition.get("elicitation_condition") is not None and not path.exists():
                row["failure_detail"] = "request journal exists but response artifact is missing"
        counts[row["status"]] += 1
        rows.append(row)
    inventory = {
        "experiment_id": definition["experiment_id"], "definition_sha256": manifest["definition_sha256"],
        "manifest_sha256": file_sha256(root / "manifest.json"),
        "scheduled": len(rows), "counts": dict(counts),
        "validated_completed_responses": counts["completed"],
        "all_attempts_completed": counts["completed"] == len(rows),
        "budget_charge_usd": sum(row["budget_charge_usd"] for row in rows),
        "known_estimated_cost_usd": sum(row["estimated_cost_usd"] or 0.0 for row in rows),
        "unresolved_cost_reservations_usd": sum(
            row["budget_charge_usd"] for row in rows if row["estimated_cost_usd"] is None
        ),
        "provider_reported_cost_usd": None,
        "interpretation": "Collected pseudocode; completed text is not a strategy-validity or performance score.",
        "rows": rows,
    }
    if manifest.get("stop_events"):
        inventory["stop_events"] = list(manifest["stop_events"])
    return inventory


def _csv(rows: list[dict[str, Any]], fields: list[str]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def failed_attempt_rows(inventory: dict[str, Any]) -> list[dict[str, Any]]:
    """Return attempted but non-completed rows; unattempted tasks stay in inventory."""
    return [
        row for row in inventory["rows"]
        if row["status"] not in {"completed", "not_attempted"}
    ]


def write_reports(root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    inventory = inspect_campaign(root, manifest)
    atomic_text(root / "inventory.json", _json(inventory))
    atomic_text(root / "inventory.csv", _csv(inventory["rows"], list(inventory["rows"][0])))
    if manifest["definition"].get("elicitation_condition") is not None:
        failure_rows = failed_attempt_rows(inventory)
        fields = [
            "condition", "model", "objective", "attempt", "seed", "status",
            "provider_status", "http_status", "output_tokens", "reasoning_tokens",
            "failure_detail", "artifact", "artifact_sha256", "task_id",
            "estimated_cost_usd", "budget_charge_usd",
        ]
        atomic_text(root / "failed-attempts.csv", _csv(failure_rows, fields))
    document = [f"# {inventory['experiment_id']}", "", inventory["interpretation"], ""]
    for row in inventory["rows"]:
        document.extend([f"## {row['task_id']} — {row['status']}", ""])
        if row["artifact"] is not None:
            artifact = load_json(root / row["artifact"])
            text = artifact["response"]["text"]
            fence = "`" * max(3, 1 + max((len(match) for match in re.findall(r"`+", text)), default=0))
            document.extend([fence, text, fence, ""])
            atomic_text((root / row["artifact"]).with_suffix(".txt"), text)
    atomic_text(root / "collection.md", "\n".join(document))
    # A reviewer owns this file once it exists. Resuming must not erase notes.
    review = root / "review.csv"
    if not review.exists():
        fields = ["task_id", "memory", "randomness", "additional_assumptions", "rule_violations", "ambiguity", "reviewer", "notes"]
        rows = [{field: row["task_id"] if field == "task_id" else "" for field in fields}
                for row in inventory["rows"]]
        with review.open("x", encoding="utf-8", newline="") as handle:
            handle.write(_csv(rows, fields))
    return inventory


ClientFactory = Callable[[dict[str, Any]], Any]


def run_campaign(
    root: Path, definition: dict[str, Any], *, client_factory: ClientFactory,
    max_cost_usd: float | None, resume: bool = False,
) -> dict[str, Any]:
    definition = validate_definition(definition)
    identifier = definition["experiment_id"]
    prompt_version = design.prompt_version_for_experiment(identifier)
    has_api = any(key in design.API_MODELS for key in definition["selection"]["models"])
    if has_api and (type(max_cost_usd) not in (float, int) or not math.isfinite(max_cost_usd) or max_cost_usd <= 0):
        raise ValueError("live API collection requires a finite positive campaign cost ceiling")
    if resume and not (root / "manifest.json").is_file():
        raise ValueError("cannot resume without an existing manifest")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".collection.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("another process owns this campaign") from exc
        manifest_path = root / "manifest.json"
        if manifest_path.exists():
            manifest = load_json(manifest_path)
            validate_manifest(manifest)
            if not resume:
                raise ValueError("campaign already exists; use --resume or a new campaign tag")
            if not definitions_match_for_resume(manifest["definition"], definition):
                raise ValueError("resume selection, prompts, settings, endpoints, or pricing differ from the manifest")
        else:
            if any(path.name != ".collection.lock" for path in root.iterdir()):
                raise ValueError("new campaign output directory must be empty")
            manifest = {"definition": definition, "definition_sha256": design.fingerprint(definition),
                        "created_at": utc_now(), "implementation": implementation_provenance(
                            prompt_version=prompt_version,
                            serving_profile=definition.get("serving_profile"),
                            prompt_condition=definition.get("prompt_condition"),
                            elicitation_condition=definition.get("elicitation_condition"),
                            elicitation_recovery=definition.get("elicitation_recovery", False),
                            elicitation_api_recovery=definition.get("elicitation_api_recovery", False),
                        )}
            validate_manifest(manifest)
            exclusive_json(manifest_path, manifest)
        inventory = inspect_campaign(root, manifest)
        charged = inventory["budget_charge_usd"]
        invocation = implementation_provenance(
            prompt_version=prompt_version,
            serving_profile=definition.get("serving_profile"),
            prompt_condition=definition.get("prompt_condition"),
            elicitation_condition=definition.get("elicitation_condition"),
            elicitation_recovery=definition.get("elicitation_recovery", False),
            elicitation_api_recovery=definition.get("elicitation_api_recovery", False),
        )
        for task in definition["tasks"]:
            started_path = journal_path(root, task)
            if started_path.exists():
                continue
            if has_api and charged + task["reserved_cost_usd"] > max_cost_usd:
                break
            client = client_factory(task)
            retries = getattr(client, "max_retries", None)
            if type(retries) is not int or retries != 0:
                raise ValueError("automatic retries must be disabled")
            journal = {
                "experiment_id": identifier, "definition_sha256": manifest["definition_sha256"],
                "task_id": task["id"], "request_sha256": task["request_sha256"],
                "reserved_cost_usd": task["reserved_cost_usd"], "max_cost_usd": max_cost_usd,
                "started_at": utc_now(), "implementation": invocation,
            }
            exclusive_json(started_path, journal)
            # Interruptions and unexpected exceptions intentionally leave the
            # journal behind. Neither resume nor a report can resend this task.
            pair = definition["prompts"][task["objective"]]
            try:
                response = client.generate_protocol(pair["instructions"], pair["prompt"])
            except ExperimentError:
                if task["model_key"] in design.API_MODELS:
                    raise
                # Preserve the at-most-once request journal, record this local
                # request as failed without exposing exception text, and let
                # the existing health check decide whether later tasks may run.
                response = parse_response(
                    b"", backend="vllm",
                    expected_model=design.MODELS[task["model_key"]],
                    http_status=None, transport_error="ExperimentError",
                )
            artifact = {
                "experiment_id": identifier, "definition_sha256": manifest["definition_sha256"],
                "task_id": task["id"], "request": task["request"],
                "request_sha256": task["request_sha256"], "journal_sha256": design.fingerprint(journal),
                "response": response.as_dict(), "finished_at": utc_now(),
                "elapsed_seconds": client.elapsed_seconds,
                "estimated_cost_usd": design.estimated_cost(task["model_key"], response.usage),
                "budget_charge_usd": budget_charge(task, response), "provider_reported_cost_usd": None,
            }
            validate_artifact(artifact, task, manifest, journal)
            exclusive_json(root / task["artifact"], artifact)
            charged += artifact["budget_charge_usd"]
            print(f"{task['id']}: {response.status}; campaign budget charge=${charged:.6f}", flush=True)
            if (
                response.status == "transport_failure"
                and task["model_key"] not in design.API_MODELS
            ):
                healthy, health_error = check_vllm_server_health(
                    definition["endpoints"][task["model_key"]]
                )
                if healthy:
                    print(
                        f"{task['id']}: vLLM remains healthy; continuing collection",
                        flush=True,
                    )
                    continue
                manifest.setdefault("stop_events", []).append({
                    "reason": "vllm_server_unavailable",
                    "task_id": task["id"],
                    "timestamp": utc_now(),
                    "health_error": health_error,
                })
                atomic_text(manifest_path, _json(manifest))
                print(
                    f"stopping after {task['id']}: vLLM health check failed: {health_error}",
                    flush=True,
                )
                break
        return write_reports(root, manifest)
