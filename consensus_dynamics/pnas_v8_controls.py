"""V8-only adapters for retained mechanism experiments.

The legacy control modules are used as sources for mechanics, question text,
and history serialization only.  This module registers fresh V8 identities,
loads only hash-pinned V8 parent artifacts, and derives every event/checkpoint
from those parents at runtime.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import pnas_individual_v8 as v8

CONTROL_FAMILIES = ("scripted-parents", "fixed-shadow", "arrivals", "withdrawals", "belief-probes", "rationale-probes")
ARRIVAL_PATTERNS = ("one", "simultaneous", "staggered")
FORK_ELIGIBILITY = ("all", "focal-incorrect")
COLLECTION_WINDOWS = ("full", "figure2")
FOCAL_FORK_OBSERVATION_POINT = "saved_parent_after_action_at_Rf"
WITHDRAWAL_ARMS = ("keep", "withdraw_one", "withdraw_both", "withdraw_consecutive")
QUESTION_TYPES = ("belief", "confidence", "terminal_action")
USAGE_FIELDS = ("input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens")
CONTROL_EXPERIMENT_ID = "pnas_individual_v8_controls_v1"
from .gemma_scripted_explorer import ASSIGNMENT_NAMESPACE as PARENT_ASSIGNMENT_NAMESPACE


def fingerprint(value: Any) -> str:
    payload = value if isinstance(value, str) else json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def counts(votes: list[int], agent: int) -> tuple[int, int]:
    if len(votes) != 10 or type(agent) is not int or not 0 <= agent < 10:
        raise ValueError("relative feedback requires ten votes and a valid observer")
    agree = sum(v == votes[agent] for i, v in enumerate(votes) if i != agent)
    return agree, 9 - agree


def _require_v8_input(game: Mapping[str, Any]) -> None:
    """Prevent dynamic task selection from accepting a prior-version history."""
    config = game.get("config")
    if not isinstance(config, Mapping) or config.get("prompt_version") != v8.PROMPT_VERSION:
        raise ValueError("V8 controls accept only V8 parent histories")


def v8_instructions(*, is_source: bool, family: str, population_size: int = 10) -> str:
    """Render the registry-selected individual V8 role prompt without aliases."""
    from .experiment import role_instructions

    return role_instructions(is_source, instruction_variant="individual_goal", prompt_version="v8",
        protocol_variant=v8.family(family).design if hasattr(v8.family(family), "design") else _design_for_family(family),
        population_size=population_size)


def _design_for_family(family: str) -> str:
    """Translate a registry family key only to its already registered design ID."""
    mapping = {
        "scripted-parents": v8.PARENT_DESIGN,
        "fixed-shadow": v8.SHADOW_DESIGN,
        "arrivals": v8.ARRIVAL_DESIGNS[0],
        "withdrawals": v8.WITHDRAWAL_DESIGNS[0],
        "belief-probes": v8.PROBE_DESIGNS[0],
        "rationale-probes": v8.RATIONALE_DESIGNS[0],
    }
    if family not in mapping:
        raise ValueError(f"unsupported V8 control family: {family}")
    return mapping[family]


def protocol_design(family: str, *, treatment: str | None = None, probe_version: str = "v1") -> str:
    """Return the precise V8 protocol design for one adapter artifact."""
    if family == "scripted-parents":
        return v8.PARENT_DESIGN
    if family == "fixed-shadow":
        return v8.SHADOW_DESIGN
    if family == "arrivals":
        treatment = {"single": "one", "consecutive": "staggered"}.get(treatment, treatment)
        if treatment not in ARRIVAL_PATTERNS:
            raise ValueError("arrivals require one, simultaneous, or staggered treatment")
        return {"one": v8.PARENT_DESIGN, "simultaneous": v8.ARRIVAL_DESIGNS[1],
                "staggered": v8.ARRIVAL_DESIGNS[2]}[treatment]
    if family == "withdrawals":
        if treatment not in ("support-cycle", "sweep", "withdraw-one", "two-followup"):
            raise ValueError("withdrawals require support-cycle, sweep, or withdraw-one")
        return v8.WITHDRAWAL_DESIGNS[1 if treatment == "support-cycle" else
                                     2 if treatment == "withdraw-one" else 0]
    if family == "rationale-probes":
        if treatment not in ("departure", "supported"):
            raise ValueError("rationale probes require departure or supported selection")
        return v8.RATIONALE_DESIGNS[0 if treatment == "departure" else 1]
    if family == "belief-probes":
        if treatment not in ("departure", "supported"):
            raise ValueError("belief probes require departure or supported selection")
        if probe_version not in ("v1", "v2"):
            raise ValueError("unregistered V8 probe version")
        designs = v8.PROBE_DESIGNS if probe_version == "v1" else v8.PROBE_V2_DESIGNS
        return designs[0 if treatment == "departure" else 1]
    raise ValueError(f"unsupported V8 control family: {family}")


def select_task_shard(tasks: Iterable[Mapping[str, Any]], *, shard_index: int,
                      shard_count: int) -> list[dict[str, Any]]:
    """Select a stable ordinal-modulo shard and bind it into each task record."""
    if (type(shard_index) is not int or type(shard_count) is not int or shard_count < 1
            or not 0 <= shard_index < shard_count):
        raise ValueError("shard index/count is invalid")
    rows = list(tasks)
    all_task_ids = [task.get("task_id") for task in rows]
    if (any(type(task_id) is not str or not task_id for task_id in all_task_ids)
            or len(set(all_task_ids)) != len(all_task_ids)):
        raise ValueError("sharded schedules need nonempty unique task IDs before selection")
    selected = [dict(task, shard_index=shard_index, shard_count=shard_count)
                for ordinal, task in enumerate(rows) if ordinal % shard_count == shard_index]
    task_ids = [task.get("task_id") for task in selected]
    if (any(type(task_id) is not str or not task_id for task_id in task_ids)
            or len(set(task_ids)) != len(task_ids)):
        raise ValueError("sharded tasks need nonempty unique task IDs")
    return selected


def read_task_ids_file(path: Path) -> dict[str, Any]:
    """Read an explicit recovery selection; bind both file bytes and task IDs."""
    path = path.resolve()
    raw = path.read_bytes()
    task_ids = json.loads(raw)
    if (type(task_ids) is not list or not task_ids
            or any(type(task_id) is not str or not task_id for task_id in task_ids)
            or len(set(task_ids)) != len(task_ids)):
        raise ValueError("task IDs file must be a nonempty JSON array of unique nonempty task IDs")
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "task_ids": task_ids}


def select_task_ids(tasks: Iterable[Mapping[str, Any]], selection: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Select exact final task identities in registered order, never widen a retry."""
    rows = list(tasks)
    scheduled = [row["task_id"] for row in rows]
    requested = selection["task_ids"]
    if len(set(scheduled)) != len(scheduled) or set(requested) - set(scheduled):
        raise ValueError("task IDs selection contains unknown tasks or the schedule has duplicate IDs")
    chosen = set(requested)
    return [dict(row) for row in rows if row["task_id"] in chosen]


def _input_records(manifest: Mapping[str, Any], *, require_task_id: bool = False) -> list[dict[str, Any]]:
    inputs = manifest.get("inputs")
    if type(inputs) is not list:
        raise ValueError("V8 parent manifest must contain an inputs list")
    normalized = []
    seen = set()
    seen_paths = set()
    for row in inputs:
        if type(row) is not dict:
            raise ValueError("parent input rows must be objects")
        path = row.get("path")
        digest = row.get("sha256")
        if type(path) is not str or not Path(path).is_absolute():
            raise ValueError("parent input path must be absolute")
        if type(digest) is not str or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("parent input SHA-256 is invalid")
        task_id = row.get("task_id")
        if task_id is None and not require_task_id:
            model, support, replicate = row.get("model"), row.get("support"), row.get("replicate")
            if (type(model) is not str or not model or type(support) is not int
                    or type(replicate) is not int or support < 1 or replicate < 1):
                raise ValueError("baseline parent rows without task IDs need model/support/replicate")
            task_id = f"{model}/support-{support:02d}/rep-{replicate:02d}"
        if type(task_id) is not str or not task_id or task_id in seen:
            raise ValueError("parent task IDs must be nonempty and unique")
        resolved_path = str(Path(path).resolve())
        if resolved_path in seen_paths:
            raise ValueError("parent artifact paths must be unique")
        seen.add(task_id)
        seen_paths.add(resolved_path)
        normalized.append({**row, "task_id": task_id})
    return normalized


def read_parent_manifest(path: Path, *, expected_kind: str, expected_design: str | Iterable[str],
                         expected_models: Iterable[str] | None = None) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Load and validate a V8-only parent inventory, preserving its byte hash."""
    manifest_path = path.resolve()
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    if (manifest.get("campaign_family") != v8.CAMPAIGN_FAMILY
            or manifest.get("prompt_version") != "v8"
            or manifest.get("objective") != "individual"
            or manifest.get("kind") != expected_kind):
        raise ValueError("parent manifest is not the expected V8 individual campaign kind")
    if "status" in manifest and manifest.get("status") != "complete":
        raise ValueError("incomplete parent manifests cannot be used as a V8 source")
    if expected_kind in ("scripted-parents", "arrivals") and manifest.get("status") != "complete":
        raise ValueError("custom V8 parent manifests must explicitly report complete status")
    expected_designs = {expected_design} if isinstance(expected_design, str) else set(expected_design)
    manifest_design = manifest.get("protocol_design")
    if manifest_design not in expected_designs and manifest_design is not None:
        raise ValueError("parent manifest protocol design differs")
    registered_selection = None
    definition_union = {}
    if expected_kind == "scripted-parents" and "source_definitions" in manifest:
        definitions = manifest["source_definitions"]
        if type(definitions) is not list or not definitions:
            raise ValueError("parent definition union must be a nonempty list")
        for ref in definitions:
            if type(ref) is not dict:
                raise ValueError("parent definition union entries must be objects")
            definition_path, definition_sha = ref.get("path"), ref.get("sha256")
            if (type(definition_path) is not str or not Path(definition_path).is_absolute()
                    or not Path(definition_path).is_file()
                    or file_sha256(Path(definition_path)) != definition_sha):
                raise ValueError("parent definition union source path/hash differs")
            key = str(Path(definition_path).resolve())
            if key in definition_union:
                raise ValueError("parent definition union repeats a source")
            selection = validated_saved_schedule(Path(definition_path))
            if (selection["family"] != expected_kind
                    or selection["protocol_design"] not in expected_designs):
                raise ValueError("parent definition union family or protocol differs")
            definition = json.loads(Path(definition_path).read_text())
            definition_union[key] = dict(sha256=definition_sha, selection=selection,
                fingerprint=fingerprint(definition),
                tasks={task["task_id"]: fingerprint(task) for task in definition["tasks"]})
    elif expected_kind in ("scripted-parents", "arrivals"):
        definition_path = manifest.get("source_definition_path")
        definition_sha = manifest.get("source_definition_sha256")
        if (type(definition_path) is not str or not Path(definition_path).is_absolute()
                or not Path(definition_path).is_file()
                or file_sha256(Path(definition_path)) != definition_sha):
            raise ValueError("custom V8 parent manifest source definition path/hash differs")
        registered_selection = validated_saved_schedule(Path(definition_path))
        if registered_selection["family"] != expected_kind:
            raise ValueError("custom V8 parent manifest points to a different registered family")
        if registered_selection["protocol_design"] not in expected_designs:
            raise ValueError("custom V8 parent manifest definition has another protocol design")
    allowed_models = set(expected_models or v8.MODEL_KEYS)
    result: dict[str, dict[str, Any]] = {}
    for meta in _input_records(manifest,
            require_task_id=expected_kind in ("scripted-parents", "arrivals")):
        if (expected_kind == "arrivals" and registered_selection is not None
                and registered_selection.get("definition_fingerprint") is not None):
            meta["source_definition_fingerprint"] = registered_selection["definition_fingerprint"]
            meta["source_task_fingerprint"] = registered_selection["task_fingerprints"].get(meta["task_id"])
        if meta.get("model") not in allowed_models:
            raise ValueError("parent model is outside the V8 family roster")
        if (expected_kind == "baseline"
                and meta.get("task_id") != f"{meta['model']}/support-{meta['support']:02d}/rep-{meta['replicate']:02d}"):
            raise ValueError("canonical V8 baseline task IDs must use registered model/support/replicate identity")
        artifact_path = Path(meta["path"]).resolve()
        if not artifact_path.is_file() or file_sha256(artifact_path) != meta["sha256"]:
            raise ValueError(f"V8 parent artifact hash mismatch: {artifact_path}")
        game = json.loads(artifact_path.read_text())
        if definition_union:
            ref_path = meta.get("source_definition_path")
            source = definition_union.get(str(Path(ref_path).resolve())) if type(ref_path) is str else None
            if (source is None or meta.get("source_definition_sha256") != source["sha256"]
                    or game.get("definition_sha256") != source["fingerprint"]
                    or meta["task_id"] not in source["selection"]["task_ids"]
                    or fingerprint(game.get("task")) != source["tasks"].get(meta["task_id"])):
                raise ValueError("parent artifact differs from its actual source definition/task")
        if (("status" in game and game.get("status") != "complete") or "pending_round" in game
                or (expected_kind in ("scripted-parents", "arrivals")
                    and game.get("status") != "complete")):
            raise ValueError("incomplete parent artifacts cannot be used as a V8 source")
        if any(key in game for key in ("failure", "error", "failure_evidence")):
            raise ValueError("failed parent artifacts cannot be used as a V8 source")
        artifact_design = meta.get("protocol_design", game.get("config", {}).get("protocol_variant", manifest_design))
        if artifact_design not in expected_designs:
            raise ValueError("parent artifact has an unregistered protocol design")
        if artifact_design in (v8.BASELINE_DESIGN, v8.REMAINING_BASELINE_DESIGN):
            from .validation import validate_artifact
            validate_artifact(game, label=f"V8 source {artifact_path}")
        validate_v8_game(game, meta, expected_design=artifact_design)
        if expected_kind == "scripted-parents":
            if game.get("experiment_id") != v8.PARENT_DESIGN:
                raise ValueError("scripted parent experiment identity differs from the V8 registry")
            validate_scripted_parent(game, meta)
        elif expected_kind == "arrivals":
            if game.get("experiment_id") != CONTROL_EXPERIMENT_ID:
                raise ValueError("arrival parent experiment identity differs from the V8 registry")
            validate_arrival_branch(game, meta)
        result[meta["task_id"]] = {"task_id": meta["task_id"], "meta": dict(meta), "path": str(artifact_path),
                                   "sha256": meta["sha256"], "game": game,
                                   "protocol_design": artifact_design}
    if registered_selection is not None and set(result) != set(registered_selection["task_ids"]):
        raise ValueError("custom V8 parent inputs do not cover the exact validated scheduled task IDs")
    if definition_union and set(result) != set().union(
            *(set(source["selection"]["task_ids"]) for source in definition_union.values())):
        raise ValueError("parent union inputs do not cover the exact validated scheduled task IDs")
    return {"path": str(manifest_path), "sha256": hashlib.sha256(raw).hexdigest(),
            "manifest": manifest}, result


def validate_v8_game(game: Mapping[str, Any], meta: Mapping[str, Any], *, expected_design: str,
                     expected_rounds: int = 16) -> None:
    """Validate the assigned V8 trajectory and its real synchronous calls."""
    from .experiment import assigned_initial_prompt, observation_prompt, role_instructions

    model = meta.get("model")
    served = v8_model(model)
    cfg = game.get("config")
    if type(cfg) is not dict:
        raise ValueError("V8 parent has no game config")
    if (game.get("protocol") != v8.protocol_id(family=expected_design)
            or game.get("seed") != meta.get("seed")
            or cfg.get("model") != served
            or cfg.get("prompt_version") != "v8"
            or cfg.get("instruction_variant") != "individual_goal"
            or cfg.get("protocol_variant") != expected_design
            or cfg.get("num_agents", cfg.get("population_size")) != 10
            or cfg.get("num_rounds") != v8.NUM_ROUNDS
            or cfg.get("decision_rounds") != v8.NUM_DECISIONS or cfg.get("state_count") != v8.NUM_ROUNDS
            or cfg.get("post_consensus_rounds") is not None
            or cfg.get("initialization") != "exact_correct_support"
            or cfg.get("initial_correct_support") != meta.get("support")):
        raise ValueError("parent artifact is not the exact registered V8 game identity")
    if (cfg.get("prompt_sha256") != v8.fingerprint(v8.render())
            or cfg.get("decision_prompt_sha256") != {
                "initial": v8.fingerprint(assigned_initial_prompt(0, 9, prompt_version="v8")),
                "later": v8.fingerprint(observation_prompt(0, 9, prompt_version="v8"))}):
        raise ValueError("V8 parent prompt/decision fingerprint differs from its registered instructions")
    if type(meta.get("replicate")) is not int or type(meta.get("support")) is not int:
        raise ValueError("parent manifest is missing support/replicate identity")
    if meta["support"] not in v8.supports_for_design(expected_design):
        raise ValueError("parent support is outside the registered design schedule")
    family_key = _family_key_for_design(expected_design)
    seed_schedule = v8.seeds_for_family(family_key)
    replicate = meta["replicate"]
    if not 1 <= replicate <= len(seed_schedule) or meta.get("seed") != seed_schedule[replicate - 1]:
        raise ValueError("parent seed does not match its registered replicate")
    rows = game.get("rounds")
    if type(expected_rounds) is not int or not 2 <= expected_rounds <= 16:
        raise ValueError("V8 validators require an assigned state plus at least one decision")
    if type(rows) is not list or len(rows) != expected_rounds:
        raise ValueError("V8 trajectory does not contain its registered round window")
    source, correct = game.get("source_index"), game.get("correct_bit")
    if type(source) is not int or not 0 <= source < 10 or type(correct) is not int or correct not in (0, 1):
        raise ValueError("invalid V8 source/correct opinion identity")
    assignment = rows[0].get("votes")
    if (type(assignment) is not list or len(assignment) != 10
            or any(type(v) is not int or v not in (0, 1) for v in assignment)
            or assignment[source] != correct or assignment.count(correct) != meta["support"]
            or rows[0].get("calls") != []):
        raise ValueError("V8 round zero must be the externally assigned exact-support state")
    if meta.get("seed") not in v8.seeds_for_family(_family_key_for_design(expected_design)):
        raise ValueError("parent seed is outside the registered V8 seed namespace")
    canonical_baseline = (expected_design in (v8.BASELINE_DESIGN, v8.REMAINING_BASELINE_DESIGN)
        and classify_v8_artifact(game) == "canonical-game")
    if canonical_baseline:
        # The canonical engine does not serialize per-call request seeds. Its
        # own validator remains mandatory; custom control calls still pin them.
        from .validation import validate_artifact
        validate_artifact(game, label="V8 canonical baseline parent")
    for r in range(1, expected_rounds):
        row, prior = rows[r], rows[r - 1].get("votes")
        if row.get("round") != r or len(row.get("votes", [])) != 10:
            raise ValueError("invalid V8 round state")
        calls = row.get("calls")
        if type(calls) is not list or len(calls) != 10:
            raise ValueError("each V8 decision round must retain ten actions")
        by_agent = {call.get("agent"): call for call in calls if type(call) is dict}
        if set(by_agent) != set(range(10)):
            raise ValueError("V8 round needs exactly one call per participant")
        actions = {}
        for a, call in by_agent.items():
            action = call.get("action")
            if action not in ("stay", "switch"):
                raise ValueError("V8 game action is outside STAY/SWITCH")
            actions[a] = action
            if a == source:
                if action != "stay":
                    raise ValueError("informed source moved")
                if (call.get("is_source") is not True
                        or call.get("decision_type") not in ("fixed_source_policy", "scripted")
                        or call.get("policy") not in ("fixed_correct_source", "fixed_informed_source_stay")
                        or call.get("response_id") is not None
                        or call.get("instructions") is not None):
                    raise ValueError("V8 informed source must be scripted without a model response")
            elif call.get("decision_type") in (None, "llm"):
                expected_instruction = role_instructions(False, instruction_variant="individual_goal",
                    prompt_version="v8", protocol_variant=expected_design)
                if call.get("instructions") != expected_instruction:
                    raise ValueError("V8 focal instructions differ from the registered prompt")
                if expected_design == v8.SHADOW_DESIGN and a not in (
                        cfg.get("focal_agent"), source):
                    focal = cfg.get("focal_agent")
                    shadow = cfg.get("shadow_opinion")
                    agree = sum((shadow if i == focal else vote) == prior[a]
                                for i, vote in enumerate(prior) if i != a)
                    feedback = (agree, 9 - agree)
                    true_agree = counts(prior, a)[0]
                    if (call.get("true_agree_count") != true_agree
                            or call.get("true_disagree_count") != 9 - true_agree):
                        raise ValueError("fixed-shadow audit lost true feedback counts")
                else:
                    feedback = counts(prior, a)
                if (call.get("agree_count"), call.get("disagree_count")) != feedback:
                    raise ValueError("V8 saved action feedback counts differ from its actual observation")
                prompt = (assigned_initial_prompt if r == 1 else observation_prompt)(
                    *feedback, population_size=10, prompt_version="v8")
                if call.get("prompt") != prompt:
                    raise ValueError("V8 action prompt differs from current relative counts")
                expected_seed = _request_seed(meta["seed"], a, r)
                if canonical_baseline and "request_seed" in call and call["request_seed"] != expected_seed:
                    raise ValueError("V8 action request seed differs from the registered round seed")
                if call.get("request_seed") != expected_seed:
                    attempts = call.get("request_attempts")
                    last_seed = attempts[-1].get("request_seed") if type(attempts) is list and attempts else None
                    canonical_omission = (canonical_baseline and "request_seed" not in call
                        and "request_attempts" not in call)
                    if not canonical_omission and last_seed != expected_seed:
                        raise ValueError("V8 action request seed differs from the registered round seed")
        expected_votes = [1 - vote if actions[a] == "switch" else vote for a, vote in enumerate(prior)]
        if (row["votes"] != expected_votes or row.get("correct_support") != expected_votes.count(correct)
                or row["votes"][source] != correct):
            raise ValueError("V8 state transition is not synchronous or source-fixed")


def read_arrival_window_manifest(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Accept intentional arrival windows only for the dedicated Return collector."""
    path = path.resolve()
    raw = path.read_bytes()
    manifest = json.loads(raw)
    if (manifest.get("kind") != "arrival-windows" or manifest.get("status") != "complete"
            or manifest.get("campaign_family") != v8.CAMPAIGN_FAMILY
            or manifest.get("prompt_version") != "v8" or manifest.get("objective") != "individual"):
        raise ValueError("Return inputs require a complete V8 arrival-window manifest")
    definition_path = Path(manifest.get("source_definition_path", ""))
    if (not definition_path.is_absolute() or not definition_path.is_file()
            or file_sha256(definition_path) != manifest.get("source_definition_sha256")):
        raise ValueError("arrival-window manifest source definition path/hash differs")
    selection = validated_saved_schedule(definition_path)
    if selection.get("collection_window") != "figure2" or selection["family"] != "arrivals":
        raise ValueError("arrival-window manifest does not pin a Figure 2 arrival selection")
    result = {}
    for meta in _input_records(manifest, require_task_id=True):
        artifact_path = Path(meta["path"]).resolve()
        if not artifact_path.is_file() or file_sha256(artifact_path) != meta["sha256"]:
            raise ValueError("arrival observation-window input hash differs")
        game = json.loads(artifact_path.read_text())
        meta.update(source_definition_fingerprint=selection["definition_fingerprint"],
            source_task_fingerprint=selection["task_fingerprints"].get(meta["task_id"]))
        validate_arrival_observation_window(game, meta)
        result[meta["task_id"]] = {"task_id": meta["task_id"], "path": str(artifact_path),
            "sha256": meta["sha256"], "meta": meta, "game": game,
            "protocol_design": game["config"]["protocol_variant"]}
    if set(result) != set(selection["task_ids"]):
        raise ValueError("arrival-window inputs do not cover the exact frozen task selection")
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "manifest": manifest}, result


def _request_seed(seed: int, agent: int, round_number: int) -> int:
    from .vllm_activation import request_seed_for_round
    return request_seed_for_round(sampling_seed=seed, agent_index=agent, round_number=round_number)


def _custom_meta(game: Mapping[str, Any], meta: Mapping[str, Any]) -> dict[str, Any]:
    task = game.get("task")
    if (type(task) is not dict or game.get("task_id") != meta.get("task_id")
            or task.get("task_id") != meta.get("task_id")
            or task.get("model") != meta.get("model")
            or task.get("support") != meta.get("support")
            or task.get("replicate") != meta.get("replicate")
            or task.get("seed") != meta.get("seed")):
        raise ValueError("custom V8 task, manifest, and game identities differ")
    return dict(meta)


def _validate_custom_llm_calls(game: Mapping[str, Any]) -> None:
    from .gemma_scripted_explorer_engine import validate_focal_call

    seen_ids = set()
    for row in game["rounds"][1:]:
        for call in row["calls"]:
            if call.get("decision_type") != "llm":
                continue
            validate_focal_call(call)
            response_id = call["response_id"]
            if response_id in seen_ids:
                raise ValueError("V8 LLM response IDs must be unique within a saved history")
            seen_ids.add(response_id)


def validate_scripted_parent(game: Mapping[str, Any], meta: Mapping[str, Any]) -> None:
    """Check the custom R0 initializer and all eight fixed-majority roles."""
    from .experiment import (assigned_initial_prompt, observation_prompt,
                             role_instructions, rules_for_instruction_variant)
    from scripts.experiments.control.probes._fixed_majority_runtime import (
        build_fixed_majority_design, prepare_round,
    )

    _custom_meta(game, meta)
    validate_v8_game(game, meta, expected_design=v8.PARENT_DESIGN)
    _validate_custom_llm_calls(game)
    task = game["task"]
    assignment = build_fixed_majority_design(task["seed"],
        assignment_namespace=PARENT_ASSIGNMENT_NAMESPACE,
        initial_correct_support=task["support"], focal_initially_correct=False)
    cfg = game["config"]
    if (game.get("artifact_schema") != "pnas_v8_scripted_parent_game_v1"
            or game.get("experiment_id") != v8.PARENT_DESIGN
            or game.get("protocol") != v8.protocol_id(family=v8.PARENT_DESIGN)
            or cfg.get("protocol_variant") != v8.PARENT_DESIGN
            or game.get("status") != "complete"
            or cfg.get("custom_initializer") != "gemma4_scripted_explorer_v1"
            or cfg.get("focal_agent") != assignment.focal_index
            or cfg.get("majority_follower_indices") != list(assignment.majority_follower_indices)
            or game.get("source_index") != assignment.source_index
            or game.get("correct_bit") != assignment.correct_bit
            or game["rounds"][0]["votes"] != list(assignment.initial_votes)):
        raise ValueError("V8 scripted parent differs from its registered custom R0 assignment")
    rules = rules_for_instruction_variant("individual_goal", prompt_version="v8")
    instruction = role_instructions(False, instruction_variant="individual_goal", prompt_version="v8",
                                    protocol_variant=v8.PARENT_DESIGN)
    prompts = {"initial": assigned_initial_prompt(0, 9, population_size=10, prompt_version="v8"),
               "later": observation_prompt(0, 9, population_size=10, prompt_version="v8")}
    if (cfg.get("prompt_sha256") != v8.fingerprint(rules)
            or cfg.get("decision_prompt_sha256") != {k: v8.fingerprint(p) for k, p in prompts.items()}
            or game.get("contract_sha256") != v8.fingerprint({"protocol": v8.protocol_id(family=v8.PARENT_DESIGN),
                                                               "rules": rules, "instructions": instruction})):
        raise ValueError("V8 scripted parent prompt/core contract fingerprint differs")
    for r in range(1, 16):
        row = game["rounds"][r]
        expected = prepare_round(game["rounds"][r - 1]["votes"], assignment)
        observed = {call["agent"]: call for call in row["calls"]}
        for expected_call in expected.scripted_calls:
            if observed.get(expected_call["agent"]) != expected_call:
                raise ValueError("V8 scripted parent source/majority action or feedback differs")


def _load_referenced_parent(game: Mapping[str, Any], meta: Mapping[str, Any]) -> dict[str, Any]:
    ref = game.get("parent")
    task = game.get("task")
    if type(ref) is not dict or type(task) is not dict:
        raise ValueError("custom V8 child has no pinned parent reference")
    parent_path = ref.get("path")
    parent_sha = ref.get("sha256")
    if (type(parent_path) is not str or not Path(parent_path).is_absolute()
            or not Path(parent_path).is_file()
            or type(parent_sha) is not str or file_sha256(Path(parent_path)) != parent_sha):
        raise ValueError("custom V8 child parent hash/path is invalid")
    source = json.loads(Path(parent_path).read_text())
    window_source = source.get("artifact_schema") in ("pnas_v8_arrival_observation_window_v1",
        "pnas_v8_support_cycle_observation_window_v1")
    if (("status" in source and source.get("status") != ("window_complete" if window_source else "complete"))
            or "pending_round" in source
            or any(key in source for key in ("failure", "error", "failure_evidence"))):
        raise ValueError("custom V8 child source is incomplete or failed")
    source_design = source.get("config", {}).get("protocol_variant")
    source_task_id = task.get("checkpoint_parent_task_id",
        task.get("parent_task_id", task.get("source_task_id")))
    source_meta = {"task_id": source_task_id, "model": meta["model"],
        "support": meta["support"], "replicate": meta["replicate"], "seed": meta["seed"],
        "protocol_design": source_design}
    if (ref.get("task_id") != source_meta["task_id"]
            or source_design not in v8.DESIGNS):
        raise ValueError("custom V8 child points to another task or an unregistered parent design")
    if (ref.get("protocol") != source.get("protocol") or ref.get("seed") != source.get("seed")
            or ref.get("support") != source.get("config", {}).get("initial_correct_support")):
        raise ValueError("custom V8 child parent scientific identity differs")
    actual_source_id = source.get("task_id", source.get("task", {}).get("task_id"))
    if (source_design not in (v8.BASELINE_DESIGN, v8.REMAINING_BASELINE_DESIGN)
            and actual_source_id is not None and actual_source_id != source_task_id):
        raise ValueError("custom V8 parent file task identity differs from its manifest reference")
    if source_design in (v8.BASELINE_DESIGN, v8.REMAINING_BASELINE_DESIGN):
        from .validation import validate_artifact
        validate_artifact(source, label=f"V8 upstream parent {parent_path}")
    validate_v8_game(source, source_meta, expected_design=source_design,
        expected_rounds=len(source.get("rounds", [])) if window_source else 16)
    if window_source:
        (validate_support_cycle_observation_window if source.get("artifact_schema") ==
            "pnas_v8_support_cycle_observation_window_v1" else validate_arrival_observation_window)(source, source_meta)
    elif source.get("artifact_schema") == "pnas_v8_scripted_parent_game_v1":
        validate_scripted_parent(source, source_meta)
    elif source.get("artifact_schema") == "pnas_v8_control_game_v1":
        if source_design == v8.SHADOW_DESIGN:
            validate_fixed_shadow_game(source, source_meta)
        else:
            validate_arrival_branch(source, source_meta)
    elif source.get("artifact_schema") == "pnas_v8_arrival_game_v1":
        source_task = source.get("task", {})
        if source_task.get("treatment") in ARRIVAL_PATTERNS:
            validate_arrival_branch(source, source_meta)
        else:
            validate_support_cycle_keep(source, source_meta)
    elif source.get("artifact_schema") == "pnas_v8_withdrawal_game_v1":
        validate_withdrawal_branch(source, source_meta)
    return {"task_id": source_meta["task_id"], "path": str(Path(parent_path).resolve()),
        "sha256": parent_sha, "meta": source_meta, "game": source,
        "protocol_design": source_design}


def validate_fixed_shadow_game(game: Mapping[str, Any], meta: Mapping[str, Any]) -> None:
    """Validate a fresh-R0 shadow game and its fixed per-agent shadow mask."""
    _custom_meta(game, meta)
    validate_v8_game(game, meta, expected_design=v8.SHADOW_DESIGN)
    _validate_custom_llm_calls(game)
    if (game.get("artifact_schema") != "pnas_v8_fixed_shadow_game_v1"
            or game.get("experiment_id") != CONTROL_EXPERIMENT_ID
            or game.get("protocol") != v8.protocol_id(family=v8.SHADOW_DESIGN)
            or game.get("config", {}).get("protocol_variant") != v8.SHADOW_DESIGN
            or game.get("status") != "complete"):
        raise ValueError("fixed-shadow artifact identity or completion status differs")
    parent = _load_referenced_parent(game, meta)
    task, source_game = game["task"], parent["game"]
    focal, source = task.get("focal_agent"), source_game["source_index"]
    if (task.get("source_task_id") != parent["task_id"]
            or task.get("source_sha256") != parent["sha256"]
            or game.get("parent", {}).get("task_id") != parent["task_id"]
            or game.get("parent", {}).get("sha256") != parent["sha256"]
            or game.get("parent", {}).get("path") != parent["path"]
            or game.get("parent", {}).get("protocol") != source_game["protocol"]
            or type(focal) is not int or focal == source
            or game["config"].get("focal_agent") != focal
            or game["config"].get("shadow_opinion") != source_game["rounds"][0]["votes"][focal]
            or game["rounds"][0] != source_game["rounds"][0]):
        raise ValueError("fixed-shadow artifact source, focal, or R0 identity differs")
    for row in game["rounds"][1:]:
        if {call["agent"] for call in row["calls"] if call.get("decision_type") == "llm"} != set(range(10)) - {source}:
            raise ValueError("fixed-shadow must collect fresh model actions from all nine uninformed agents")


def validate_custom_game(game: Mapping[str, Any], meta: Mapping[str, Any], *,
                         expected_design: str | None = None) -> dict[str, Any]:
    """Validate a saved V8 control trajectory for analysis or downstream reuse."""
    if (game.get("status") != "complete" or "pending_round" in game
            or any(key in game for key in ("failure", "error", "failure_evidence"))):
        raise ValueError("custom V8 trajectory is incomplete or failed")
    design = expected_design or game.get("config", {}).get("protocol_variant")
    if not isinstance(design, str):
        raise ValueError("custom V8 game has no registered protocol design")
    validate_v8_game(game, meta, expected_design=design)
    schema = game.get("artifact_schema")
    if schema == "pnas_v8_scripted_parent_game_v1":
        validate_scripted_parent(game, meta)
    elif schema == "pnas_v8_fixed_shadow_game_v1":
        validate_fixed_shadow_game(game, meta)
    elif schema == "pnas_v8_arrival_game_v1":
        if game.get("task", {}).get("treatment") in ARRIVAL_PATTERNS:
            validate_arrival_branch(game, meta)
        else:
            validate_support_cycle_keep(game, meta)
    elif schema == "pnas_v8_withdrawal_game_v1":
        validate_withdrawal_branch(game, meta)
    else:
        raise ValueError("unknown V8 custom game artifact schema")
    return dict(game)


def analysis_game_record(game: Mapping[str, Any], *, path: Path, sha256: str,
                         model: str | None = None, family: str | None = None,
                         condition: str | None = None) -> dict[str, Any]:
    """Adapt a validated custom game to the V8 analyzer's standard record shape."""
    if not path.is_file() or file_sha256(path) != sha256:
        raise ValueError("custom V8 analysis artifact path/hash differs")
    task = game.get("task")
    if type(task) is not dict:
        raise ValueError("custom V8 analysis record requires a task identity")
    key = model or task.get("model")
    if key is None:
        raise ValueError("custom V8 analysis record is missing its model key")
    if family is None:
        family = {"pnas_v8_scripted_parent_game_v1": "scripted-parents",
            "pnas_v8_fixed_shadow_game_v1": "fixed-shadow",
            "pnas_v8_arrival_game_v1": ("withdrawals" if task.get("treatment") == "support-cycle" else "arrivals"),
            "pnas_v8_withdrawal_game_v1": "withdrawals"}.get(game.get("artifact_schema"))
    if family is None:
        raise ValueError("custom V8 analysis family is not registered")
    if condition is None:
        condition = task.get("requested_treatment", task.get("treatment"))
        if family == "arrivals":
            condition = {"one": "single", "staggered": "consecutive"}.get(condition, condition)
    return {"path": str(path.resolve()), "sha256": sha256, "model": key,
        "support": task["support"], "replicate": task["replicate"], "seed": task["seed"],
        "family": family, "condition": condition, "population_size": 10,
        "protocol": game["protocol"],
        "game": dict(game)}


def load_custom_game_record(path: Path, *, expected_design: str | None = None,
                            model: str | None = None) -> dict[str, Any]:
    """Hash, validate and adapt one saved custom trajectory for the V8 analyzer."""
    path = path.resolve()
    if not path.is_file():
        raise ValueError("custom V8 analysis artifact does not exist")
    raw = path.read_bytes()
    game = json.loads(raw)
    if classify_v8_artifact(game) != "custom-game":
        raise ValueError("analysis adapter expected a custom V8 game artifact")
    task = game.get("task")
    if type(task) is not dict:
        raise ValueError("custom V8 analysis artifact has no task record")
    task_model = model or task.get("model")
    if task_model is None:
        raise ValueError("custom V8 analysis task has no model key")
    meta = {"task_id": game.get("task_id"), "model": task_model,
        "support": task.get("support"), "replicate": task.get("replicate"),
        "seed": task.get("seed")}
    validate_custom_game(game, meta, expected_design=expected_design)
    return analysis_game_record(game, path=path, sha256=hashlib.sha256(raw).hexdigest(), model=task_model)


def classify_v8_artifact(value: Mapping[str, Any]) -> str:
    """Classify V8 files before dispatching to strict canonical/custom validators."""
    if type(value) is not dict:
        raise ValueError("V8 artifact root must be an object")
    config = value.get("config")
    config = config if type(config) is dict else {}
    if value.get("artifact_schema") in ("pnas_v8_arrival_observation_window_v1",
                                        "pnas_v8_support_cycle_observation_window_v1",
                                        "pnas_v8_withdrawal_observation_window_v1"):
        return "observation-window"
    custom_games = {"pnas_v8_scripted_parent_game_v1", "pnas_v8_fixed_shadow_game_v1",
        "pnas_v8_arrival_game_v1", "pnas_v8_withdrawal_game_v1"}
    if value.get("artifact_schema") in custom_games:
        return "custom-game" if config.get("prompt_version") == "v8" else "invalid"
    if value.get("artifact_schema") == "pnas_v8_rationale_probe_v1":
        from . import pnas_v8_rationale as rationale
        return "rationale-probe" if value.get("protocol") in rationale.protocol_ids().values() else "invalid"
    if value.get("artifact_schema") == "pnas_v8_belief_probe_v1":
        protocol = value.get("protocol")
        return "custom-probe" if type(protocol) is str and any(
            protocol == v8.protocol_id(family=design) for design in (*v8.PROBE_DESIGNS, *v8.PROBE_V2_DESIGNS)) else "invalid"
    if config.get("prompt_version") == "v8" and "rounds" in value:
        return "canonical-game"
    return "invalid"


def validate_probe_artifact(record: Mapping[str, Any], parent: Mapping[str, Any], *,
                            treatment: str) -> dict[str, Any]:
    """Validate an isolated V8 probe against a hash-validated baseline history."""
    from . import gemma_departure_probe_v2 as legacy
    task = record.get("task")
    if type(task) is not dict or treatment not in ("departure", "supported"):
        raise ValueError("probe task or selection treatment is invalid")
    probe_version = "v2" if record.get("protocol") in {
        v8.protocol_id(family=design) for design in v8.PROBE_V2_DESIGNS} else "v1"
    design = protocol_design("belief-probes", treatment=treatment, probe_version=probe_version)
    game = parent.get("game")
    meta = parent.get("meta")
    if type(game) is not dict or type(meta) is not dict:
        raise ValueError("probe source must be a validated V8 parent-manifest record")
    source_path = Path(parent.get("path", ""))
    if (not source_path.is_absolute() or not source_path.is_file()
            or file_sha256(source_path) != parent.get("sha256")):
        raise ValueError("probe baseline source path/hash differs")
    from .validation import validate_artifact
    validate_artifact(game, label=f"V8 probe source {source_path}")
    validate_v8_game(game, meta, expected_design=v8.BASELINE_DESIGN)
    event_rows = departure_events(game, supported_only=treatment == "supported", probe_version=probe_version)
    event = next((row for row in event_rows if row["agent"] == task.get("agent")
                  and row["decision_round"] == task.get("decision_round")), None)
    if (event is None or record.get("artifact_schema") != "pnas_v8_belief_probe_v1"
            or record.get("experiment_id") != CONTROL_EXPERIMENT_ID
            or record.get("status") != "complete"
            or "pending_request" in record
            or any(key in record for key in ("failure", "error", "failure_evidence"))
            or record.get("protocol") != v8.protocol_id(family=design)
            or record.get("treatment") != treatment or task.get("treatment") != treatment
            or task.get("parent_task_id") != parent.get("task_id")
            or task.get("source_sha256") != parent.get("sha256")
            or task.get("model") != meta.get("model")
            or any(task.get(key) != meta.get(key) for key in ("support", "replicate", "seed"))
            or task.get("task_id") != f"{parent['task_id']}/agent-{task.get('agent'):02d}/r-{task.get('decision_round'):02d}/{task.get('question')}"
            or any(task.get(key) != event.get(key) for key in event)):
        raise ValueError("probe artifact does not match its hash-pinned V8 departure event")
    if record.get("parent") != parent_reference(parent):
        raise ValueError("probe source artifact hash or task reference differs")
    expected = probe_context(game, agent=task["agent"], round_number=task["decision_round"],
        question=task["question"], design=design, supported=treatment == "supported")
    if record.get("request_context") != expected:
        raise ValueError("probe history, prompt, current counts or schema differ from the frozen source")
    response = record.get("response")
    if type(response) is not dict or type(response.get("values")) is not dict:
        raise ValueError("probe response record is invalid")
    legacy.validate_values(task["question"], response["values"])
    usage, traces = response.get("usage"), response.get("reasoning_summaries")
    if (type(response.get("response_id")) is not str or not response["response_id"]
            or type(usage) is not dict or set(usage) != set(USAGE_FIELDS)
            or any(type(usage[key]) is not int or usage[key] < 0 for key in USAGE_FIELDS)
            or usage["cached_input_tokens"] + usage["cache_write_tokens"] > usage["input_tokens"]
            or type(traces) is not list or len(traces) > 1
            or any(type(text) is not str for text in traces)):
        raise ValueError("probe response identity, usage or reasoning provenance is invalid")
    return dict(record)


def probe_analysis_record(record: Mapping[str, Any], *, path: Path | None = None,
                          sha256: str | None = None) -> dict[str, Any]:
    """Flatten a validated probe response into one descriptive analysis row."""
    task, context = record["task"], record["request_context"]
    response = record["response"]
    values = response["values"]
    answer_field, answer_value = next(iter(values.items()))
    if path is not None:
        path = path.resolve()
        if not path.is_file() or sha256 is None or file_sha256(path) != sha256:
            raise ValueError("probe analysis artifact path/hash differs")
    return {"path": str(path) if path is not None else record.get("path"),
        "sha256": sha256 or record.get("sha256"),
        "task_id": task["task_id"], "parent_task_id": task["parent_task_id"],
        "family": "belief-probes", "condition": record.get("treatment"),
        "protocol": record["protocol"],
        "model": task["model"], "support": task["support"], "replicate": task["replicate"],
        "seed": task["seed"], "agent": task["agent"], "decision_round": task["decision_round"],
        "question": task["question"], "agree_count": context["relative_agree_count"],
        "disagree_count": context["relative_disagree_count"],
        "peer_support_change": task.get("peer_support_change"), "trend": task.get("trend"),
        "post_switch_support": task.get("post_switch_support"),
        "post_switch_status": task.get("post_switch_status"), "answer_field": answer_field,
        "answer_value": answer_value, "answer": values,
        "response_id": response["response_id"], "usage": response["usage"],
        "parent_path": record["parent"]["path"], "source_sha256": task["source_sha256"],
        "history_sha256": context["history_sha256"]}


def validate_arrival_branch(game: Mapping[str, Any], meta: Mapping[str, Any]) -> None:
    _validate_arrival_branch(game, meta, observation_window=False)


def validate_arrival_observation_window(game: Mapping[str, Any], meta: Mapping[str, Any]) -> None:
    """Validate a deliberate prefix without treating it as a complete game."""
    _validate_arrival_branch(game, meta, observation_window=True)


def _validate_arrival_branch(game: Mapping[str, Any], meta: Mapping[str, Any], *,
                             observation_window: bool) -> None:
    """Recompute the current-state eligibility and synchronous arrival policy."""
    _custom_meta(game, meta)
    treatment = game.get("task", {}).get("treatment")
    expected_design = {"one": v8.ARRIVAL_DESIGNS[0],
        "simultaneous": v8.ARRIVAL_DESIGNS[1],
        "staggered": v8.ARRIVAL_DESIGNS[2]}.get(treatment)
    if expected_design is None:
        raise ValueError("arrival treatment is outside the V8 registry")
    validate_v8_game(game, meta, expected_design=expected_design,
        expected_rounds=len(game.get("rounds", [])) if observation_window else 16)
    _validate_custom_llm_calls(game)
    schema = "pnas_v8_arrival_observation_window_v1" if observation_window else "pnas_v8_arrival_game_v1"
    status = "window_complete" if observation_window else "complete"
    if (game.get("artifact_schema") != schema
            or game.get("experiment_id") != CONTROL_EXPERIMENT_ID
            or game.get("status") != status):
        raise ValueError("arrival parent is not a complete registered V8 control game")
    task = game["task"]
    parent = _load_referenced_parent(game, meta)
    if (task.get("source_sha256") != parent["sha256"]
            or game.get("parent", {}).get("sha256") != parent["sha256"]
            or game.get("parent", {}).get("path") != parent["path"]
            or task.get("parent_task_id") != parent["task_id"]):
        raise ValueError("arrival branch source hash or task identity differs")
    treatment = task.get("treatment")
    fork_eligibility = task.get("fork_eligibility", "all")
    candidates, _ = (figure2_arrival_tasks({parent["task_id"]: parent}, treatment=treatment)
        if observation_window else arrival_tasks({parent["task_id"]: parent}, treatment=treatment,
                                                 fork_eligibility=fork_eligibility))
    eligible = next((row for row in candidates if row["fork_round"] == task.get("fork_round")), None)
    if (eligible is None or eligible["task_id"] != task.get("task_id")
            or eligible["explorer_agents"] != task.get("explorer_agents")
            or task.get("source_sha256") != eligible["source_sha256"]
            or task.get("parent_path") != eligible["parent_path"]
            or task.get("parent_prefix_sha256") != eligible["parent_prefix_sha256"]
            or task.get("focal_history_sha256") != eligible["focal_history_sha256"]
            or task.get("fork_eligibility", "all") != eligible.get("fork_eligibility", "all")
            or task.get("right_censored_followups", []) != eligible.get("right_censored_followups", [])):
        raise ValueError("arrival task is not dynamically eligible from its pinned V8 parent")
    source_definition_fingerprint = meta.get("source_definition_fingerprint")
    if source_definition_fingerprint is not None:
        if (game.get("definition_sha256") != source_definition_fingerprint
                or fingerprint(task) != meta.get("source_task_fingerprint")
                or game.get("contract_sha256") != fingerprint({
                    "experiment_id": CONTROL_EXPERIMENT_ID,
                    "protocol": game.get("protocol"), "task": task})):
            raise ValueError("arrival artifact does not match its frozen risk-set definition and task identity")
    source_game = parent["game"]
    source, correct = source_game["source_index"], source_game["correct_bit"]
    focal = source_game["config"]["focal_agent"]
    followers = source_game["config"]["majority_follower_indices"]
    fork, explorers = task["fork_round"], tuple(task["explorer_agents"])
    if (game["config"].get("focal_agent") != focal
            or game["config"].get("protocol_variant") != expected_design
            or game.get("source_index") != source
            or game.get("correct_bit") != correct):
        raise ValueError("arrival branch focal or protocol identity differs")
    if game["rounds"][:fork] != source_game["rounds"][:fork]:
        raise ValueError("arrival branch changed the source history before its fork")
    if (game.get("parent", {}).get("prefix_sha256") != fingerprint(source_game["rounds"][:fork + 1])
            or game.get("parent", {}).get("focal_history_sha256") != eligible["focal_history_sha256"]):
        raise ValueError("arrival branch did not pin the exact saved source and focal history")
    source_focal = next(c for c in source_game["rounds"][fork]["calls"] if c["agent"] == focal)
    branch_focal = next(c for c in game["rounds"][fork]["calls"] if c["agent"] == focal)
    if source_focal != branch_focal:
        raise ValueError("arrival branch replaced the parent's real focal action/reasoning at its fork")
    if observation_window:
        for key in ("collection_window", "recruitment_response_round", "return_checkpoint_start",
                    "collect_through_round"):
            if task.get(key) != eligible.get(key):
                raise ValueError("arrival observation window differs from its parent-derived figure selection")
        expected_end = figure2_arrival_end(game, task)
        if (len(game["rounds"]) != expected_end + 1
                or game.get("collection_end_round") != expected_end
                or game.get("summary", {}).get("termination_reason") != "figure2_observation_window"
                or game.get("summary", {}).get("generated_llm_calls") != expected_end - fork):
            raise ValueError("arrival observation window length or request accounting differs")
    departures = ({explorers[0]: fork} if treatment == "one" else
        {agent: fork for agent in explorers} if treatment == "simultaneous" else
        {explorers[0]: fork, explorers[1]: fork + 1})
    for r in range(fork, len(game["rounds"])):
        scripted, expected_calls = scripted_actions(game["rounds"][r - 1]["votes"],
            source_index=source, correct_bit=correct, focal_index=focal, round_number=r,
            majority_followers=followers, departure_rounds=departures,
            persistent=explorers)
        actual = {call["agent"]: call for call in game["rounds"][r]["calls"]}
        for expected in expected_calls:
            if actual.get(expected["agent"]) != expected:
                raise ValueError("arrival child scripted actor, feedback, timing, or policy differs")
        expected_origin = "scripted_arrival" if r in departures.values() else "synchronous_action"
        if game["rounds"][r].get("origin") != expected_origin:
            raise ValueError("arrival intervention round provenance differs")


def _event_map(value: Mapping[str, Any], key: str) -> dict[int, int]:
    raw = value.get("config", {}).get("intervention", {}).get(key, {})
    if type(raw) is not dict:
        raise ValueError("V8 control intervention map is invalid")
    try:
        return {int(agent): int(round_number) for agent, round_number in raw.items()}
    except (TypeError, ValueError) as exc:
        raise ValueError("V8 control intervention map is invalid") from exc


def validate_support_cycle_keep(game: Mapping[str, Any], meta: Mapping[str, Any]) -> None:
    _validate_support_cycle_keep(game, meta, observation_window=False)


def validate_support_cycle_observation_window(game: Mapping[str, Any], meta: Mapping[str, Any]) -> None:
    _validate_support_cycle_keep(game, meta, observation_window=True)


def _validate_support_cycle_keep(game: Mapping[str, Any], meta: Mapping[str, Any], *,
                                  observation_window: bool) -> None:
    """Validate the fresh R15 keep-support trajectory and its dynamic entry."""
    _custom_meta(game, meta)
    _validate_custom_llm_calls(game)
    expected_design = v8.WITHDRAWAL_DESIGNS[1]
    validate_v8_game(game, meta, expected_design=expected_design,
        expected_rounds=len(game.get("rounds", [])) if observation_window else 16)
    schema = "pnas_v8_support_cycle_observation_window_v1" if observation_window else "pnas_v8_arrival_game_v1"
    if (game.get("artifact_schema") != schema
            or game.get("experiment_id") != CONTROL_EXPERIMENT_ID
            or game.get("status") != ("window_complete" if observation_window else "complete")):
        raise ValueError("support-cycle keep artifact identity or completion status differs")
    task = game["task"]
    parent = _load_referenced_parent(game, meta)
    if (task.get("treatment") != "support-cycle" or task.get("arm") != "keep"
            or task.get("parent_task_id") != parent["task_id"]
            or task.get("source_sha256") != parent["sha256"]
            or game.get("parent", {}).get("task_id") != parent["task_id"]
            or game.get("parent", {}).get("path") != parent["path"]
            or game.get("parent", {}).get("sha256") != parent["sha256"]):
        raise ValueError("support-cycle keep parent identity differs")
    candidates = first_entry_candidates({parent["task_id"]: parent})
    candidate = next((row for row in candidates if row["entry_round"] == task.get("entry_round")), None)
    if (candidate is None or candidate["focal_agent"] != task.get("focal_agent")
            or candidate["companions"] != task.get("companions")):
        raise ValueError("support-cycle keep is not based on the selected spontaneous-entry event")
    entry, companions = task["entry_round"], tuple(task["companions"])
    pattern = task.get("arrival_pattern")
    expected_arrivals = {companions[0]: entry + 1,
        companions[1]: entry + (1 if pattern == "together" else 2)}
    if pattern not in ("together", "consecutive"):
        raise ValueError("support-cycle keep arrival pattern is unregistered")
    if (_event_map(game, "arrivals") != expected_arrivals
            or _event_map(game, "departures") or _event_map(game, "withdrawals")):
        raise ValueError("support-cycle keep intervention schedule differs")
    source = parent["game"]
    focal, source_index, correct = candidate["focal_agent"], source["source_index"], source["correct_bit"]
    fork = entry + 1
    if (game["config"].get("protocol_variant") != expected_design
            or game["config"].get("focal_agent") != focal
            or game.get("source_index") != source_index
            or game.get("correct_bit") != correct
            or game["rounds"][:fork] != source["rounds"][:fork]
            or game.get("parent", {}).get("prefix_sha256") != fingerprint(source["rounds"][:fork + 1])
            or game.get("parent", {}).get("focal_history_sha256")
                != fingerprint(_history_for_agent(source["rounds"][:fork + 1], focal))):
        raise ValueError("support-cycle keep changed or failed to pin its parent history")
    original = next(c for c in source["rounds"][fork]["calls"] if c["agent"] == focal)
    observed = next(c for c in game["rounds"][fork]["calls"] if c["agent"] == focal)
    if original != observed:
        raise ValueError("support-cycle keep replaced its actual parent focal action or reasoning")
    if observation_window:
        end = figure2_support_cycle_end(game, task)
        if (task.get("collection_window") != "figure2" or len(game["rounds"]) != end + 1
                or game.get("collection_end_round") != end
                or game.get("summary", {}).get("termination_reason") != "figure2_observation_window"
                or game.get("summary", {}).get("generated_llm_calls") != end - fork):
            raise ValueError("support-cycle keep observation window or request accounting differs")
    followers = source["config"]["majority_follower_indices"]
    for r in range(fork, len(game["rounds"])):
        _, expected_calls = scripted_actions(game["rounds"][r - 1]["votes"], source_index=source_index,
            correct_bit=correct, focal_index=focal, round_number=r, majority_followers=followers,
            arrival_rounds=expected_arrivals, persistent=companions)
        actual = {call["agent"]: call for call in game["rounds"][r]["calls"]}
        if any(actual.get(call["agent"]) != call for call in expected_calls):
            raise ValueError("support-cycle keep scripted action or synchronous arrival differs")
        expected_origin = "scripted_arrival" if r in expected_arrivals.values() else "synchronous_action"
        if game["rounds"][r].get("origin") != expected_origin:
            raise ValueError("support-cycle arrival round provenance differs")


def validate_withdrawal_branch(game: Mapping[str, Any], meta: Mapping[str, Any],
                               parent: Mapping[str, Any] | None = None) -> None:
    _validate_withdrawal_branch(game, meta, parent=parent, observation_window=False)


def validate_withdrawal_observation_window(game: Mapping[str, Any], meta: Mapping[str, Any],
                                           parent: Mapping[str, Any] | None = None) -> None:
    _validate_withdrawal_branch(game, meta, parent=parent, observation_window=True)


def _validate_withdrawal_branch(game: Mapping[str, Any], meta: Mapping[str, Any], *,
                                 parent: Mapping[str, Any] | None, observation_window: bool) -> None:
    """Validate the exact checkpoint, scripted withdrawal and inherited response."""
    _custom_meta(game, meta)
    _validate_custom_llm_calls(game)
    task = game["task"]
    design = protocol_design("withdrawals", treatment=task.get("treatment"))
    validate_v8_game(game, meta, expected_design=design, expected_rounds=len(game.get("rounds", [])))
    schema = "pnas_v8_withdrawal_observation_window_v1" if observation_window else "pnas_v8_withdrawal_game_v1"
    status = "window_complete" if observation_window else "complete"
    if (game.get("artifact_schema") != schema
            or game.get("experiment_id") != CONTROL_EXPERIMENT_ID
            or game.get("status") != status):
        raise ValueError("withdrawal artifact identity or completion status differs")
    parent = parent or _load_referenced_parent(game, meta)
    source = parent["game"]
    q, arm = task.get("checkpoint_round"), task.get("arm")
    companions = tuple(task.get("companions", ()))
    if (type(q) is not int or not 1 <= q <= 13 or arm not in WITHDRAWAL_ARMS[1:]
            or len(companions) not in (1, 2)
            or task.get("checkpoint_parent_task_id") != parent["task_id"]
            or game.get("parent", {}).get("task_id") != parent["task_id"]
            or game.get("parent", {}).get("path") != parent["path"]
            or game.get("parent", {}).get("sha256") != parent["sha256"]):
        raise ValueError("withdrawal checkpoint or source identity differs")
    if task.get("treatment") not in ("support-cycle", "sweep", "withdraw-one"):
        raise ValueError("withdrawal condition is unregistered")
    focal = task.get("focal_agent")
    expected_design = protocol_design("withdrawals", treatment=task["treatment"])
    if (game["config"].get("focal_agent") != focal
            or game["config"].get("protocol_variant") != expected_design
            or game.get("source_index") != source["source_index"]
            or game.get("correct_bit") != source["correct_bit"]):
        raise ValueError("withdrawal focal or protocol identity differs")
    if task["treatment"] == "support-cycle":
        cycle_parent = {"entry_round": task.get("entry_round"), "companions": list(companions),
                        "focal_agent": focal, "task_id": parent["task_id"]}
        checkpoints, _ = support_cycle_checkpoints(source, cycle_parent,
            arrival_pattern=task.get("arrival_pattern"))
        eligible = {row["checkpoint_round"] for row in checkpoints}
    else:
        checkpoints, _ = arrival_withdrawal_checkpoints(source,
            fork_round=task.get("arrival_fork_round", task.get("fork_round")),
            explorers=companions, pattern=task.get("arrival_pattern"))
        eligible = set(checkpoints)
    if q not in eligible:
        raise ValueError("withdrawal checkpoint is not dynamically eligible from its V8 control parent")
    if game["rounds"][:q] != source["rounds"][:q]:
        raise ValueError("withdrawal branch changed the parent history before its checkpoint")
    if (game.get("parent", {}).get("prefix_sha256") != fingerprint(source["rounds"][:q + 1])
            or game.get("parent", {}).get("focal_history_sha256")
                != fingerprint(_history_for_agent(source["rounds"][:q + 1], focal))):
        raise ValueError("withdrawal branch does not pin the matched parent and focal history")
    expected_withdrawals = ({companions[0]: q} if arm == "withdraw_one" else
        {agent: q for agent in companions} if arm == "withdraw_both" else
        {companions[0]: q, companions[1]: q + 1})
    if (_event_map(game, "withdrawals") != expected_withdrawals
            or _event_map(game, "arrivals") or _event_map(game, "departures")):
        raise ValueError("withdrawal actor schedule differs from the registered arm")
    original = next(c for c in source["rounds"][q]["calls"] if c["agent"] == focal)
    observed = next(c for c in game["rounds"][q]["calls"] if c["agent"] == focal)
    if original != observed:
        raise ValueError("withdrawal branch replaced the genuine checkpoint focal action")
    followers = source["config"]["majority_follower_indices"]
    final_round = task.get("final_round")
    if type(final_round) is not int or len(game["rounds"]) != final_round + 1:
        raise ValueError("withdrawal branch horizon differs from its frozen task")
    if observation_window and (task.get("collection_window") != "figure2" or final_round != q + 2
            or game.get("collection_end_round") != final_round):
        raise ValueError("Figure 2 withdrawal must collect exactly its two-response observation window")
    for r in range(q, final_round + 1):
        _, expected_calls = scripted_actions(game["rounds"][r - 1]["votes"], source_index=source["source_index"],
            correct_bit=source["correct_bit"], focal_index=focal, round_number=r,
            majority_followers=followers, withdrawal_rounds=expected_withdrawals,
            persistent=companions)
        actual = {call["agent"]: call for call in game["rounds"][r]["calls"]}
        if any(actual.get(call["agent"]) != call for call in expected_calls):
            raise ValueError("withdrawal scripted action or synchronous transition differs")
        expected_origin = "scripted_support_withdrawal" if r in expected_withdrawals.values() else "synchronous_action"
        if game["rounds"][r].get("origin") != expected_origin:
            raise ValueError("withdrawal intervention round provenance differs")
    expected_shared = arm == "withdraw_consecutive"
    shared_rounds = game.get("shared_response_rounds", [])
    shared_ref = game.get("shared_response_parent")
    if expected_shared:
        if shared_rounds != [q + 1] or type(shared_ref) is not dict:
            raise ValueError("consecutive withdrawal lacks its inherited first-response record")
        dependency_path = Path(shared_ref.get("path", ""))
        if (not dependency_path.is_absolute() or not dependency_path.is_file()
                or file_sha256(dependency_path) != shared_ref.get("sha256")):
            raise ValueError("consecutive withdrawal first-response source hash differs")
        dependency = json.loads(dependency_path.read_text())
        if (dependency.get("status") != status
                or dependency.get("task", {}).get("arm") != "withdraw_one"
                or dependency.get("task", {}).get("checkpoint_round") != q
                or dependency.get("task", {}).get("checkpoint_parent_task_id") != parent["task_id"]):
            raise ValueError("consecutive withdrawal dependency is not this checkpoint's withdraw-one arm")
        dependency_meta = {"task_id": dependency.get("task_id"), "model": meta["model"],
            "support": meta["support"], "replicate": meta["replicate"], "seed": meta["seed"]}
        _validate_withdrawal_branch(dependency, dependency_meta, parent=parent,
            observation_window=observation_window)
        first_call = next(c for c in dependency["rounds"][q + 1]["calls"] if c["agent"] == focal)
        branch_call = next(c for c in game["rounds"][q + 1]["calls"] if c["agent"] == focal)
        if first_call != branch_call or shared_ref.get("response_id") != first_call.get("response_id"):
            raise ValueError("consecutive withdrawal did not reuse the genuine first response")
        history_hash = fingerprint(_history_for_agent(dependency["rounds"][:q + 2], focal))
        if (shared_ref.get("task_id") != dependency.get("task_id")
                or shared_ref.get("shared_round") != q + 1
                or shared_ref.get("focal_history_sha256") != history_hash
                or fingerprint(_history_for_agent(game["rounds"][:q + 2], focal)) != history_hash):
            raise ValueError("inherited first-response history differs")
    elif shared_rounds or shared_ref is not None:
        raise ValueError("nonconsecutive withdrawal unexpectedly names a shared response")
    matched = game.get("matched_control")
    if matched != {"path": parent["path"], "sha256": parent["sha256"]}:
        raise ValueError("withdrawal artifact lost its matched control")
    expected_generated = final_round - q - int(expected_shared)
    if (game.get("summary", {}).get("generated_llm_calls") != expected_generated
            or game.get("summary", {}).get("shared_inherited_llm_calls") != int(expected_shared)
            or game.get("summary", {}).get("termination_reason") != (
                "figure2_observation_window" if observation_window else
                "two_followup_decisions" if task["treatment"] == "sweep" or final_round < 15
                else "max_rounds")):
        raise ValueError("withdrawal request accounting or follow-up horizon differs")


def _history_for_agent(rounds: list[dict[str, Any]], agent: int) -> list[dict[str, Any]]:
    from .gemma_masked_explorer import history_for_agent
    return history_for_agent(rounds, agent)


def v8_model(model_key: str) -> str:
    from .vllm_model_registry import VLLM_MODEL_SPECS
    try:
        return VLLM_MODEL_SPECS[model_key].served_model
    except KeyError as exc:
        raise ValueError(f"unregistered V8 model key: {model_key}") from exc


def _family_key_for_design(design: str) -> str:
    if design == v8.PARENT_DESIGN:
        return "scripted-parents"
    if design == v8.SHADOW_DESIGN:
        return "fixed-shadow"
    if design in v8.ARRIVAL_DESIGNS:
        return "scripted-parents"
    if design in v8.WITHDRAWAL_DESIGNS:
        return "scripted-parents"
    if design in (*v8.PROBE_DESIGNS, *v8.PROBE_V2_DESIGNS):
        return "scripted-parents"
    if design == v8.BASELINE_DESIGN:
        return "baseline"
    return "baseline-remaining"


def parent_reference(parent: Mapping[str, Any], *, fork_round: int | None = None,
                     focal_agent: int | None = None) -> dict[str, Any]:
    ref = {key: parent[key] for key in ("task_id", "path", "sha256")}
    game = parent["game"]
    _require_v8_input(game)
    ref.update({"protocol": game["protocol"], "seed": game["seed"],
                "support": game["config"]["initial_correct_support"]})
    if fork_round is not None:
        ref["fork_round"] = fork_round
        ref["prefix_sha256"] = fingerprint(game["rounds"][:fork_round + 1])
        if focal_agent is not None:
            from .gemma_masked_explorer import history_for_agent
            ref["focal_history_sha256"] = fingerprint(history_for_agent(game["rounds"][:fork_round + 1], focal_agent))
    return ref


def first_spontaneous_entry(game: Mapping[str, Any]) -> int | None:
    _require_v8_input(game)
    focal = game.get("config", {}).get("focal_agent")
    if type(focal) is not int:
        focal = game.get("config", {}).get("focal_index")
    if type(focal) is not int:
        return None
    for r in range(1, min(v8.NUM_ROUNDS, len(game["rounds"]))):
        before, after = game["rounds"][r - 1]["votes"], game["rounds"][r]["votes"]
        if before[focal] != after[focal] and before.count(before[focal]) > 5 and after.count(after[focal]) < 5:
            return r
    return None


def wrong_side_followers(votes: list[int], *, correct_bit: int,
                         follower_indices: Iterable[int], count: int) -> tuple[int, ...]:
    """Select lowest-index scripted followers currently in a wrong strict majority."""
    eligible = tuple(sorted(a for a in follower_indices
        if votes[a] != correct_bit and votes.count(votes[a]) > 5))
    if len(eligible) < count:
        return ()
    return eligible[:count]


def _action(call: Mapping[str, Any]) -> str:
    value = call.get("action")
    if value not in ("stay", "switch"):
        raise ValueError("parent focal call has an invalid action")
    return value


def scripted_actions(votes: list[int], *, source_index: int, correct_bit: int,
                      focal_index: int, round_number: int,
                      majority_followers: Iterable[int],
                      departure_rounds: Mapping[int, int] | None = None,
                      arrival_rounds: Mapping[int, int] | None = None,
                      withdrawal_rounds: Mapping[int, int] | None = None,
                      persistent: Iterable[int] = ()) -> tuple[dict[int, str], list[dict[str, Any]]]:
    """Create synchronous policy actions for every scripted participant."""
    from .experiment import majority_follower_action

    departures, arrivals, withdrawals = dict(departure_rounds or {}), dict(arrival_rounds or {}), dict(withdrawal_rounds or {})
    persistent_set = set(persistent)
    followers = set(majority_followers)
    if source_index == focal_index or source_index in followers or focal_index in followers:
        raise ValueError("source, focal, and majority followers must be disjoint")
    result, calls = {}, []
    for agent in range(10):
        if agent == focal_index:
            continue
        agree, disagree = counts(votes, agent)
        if agent == source_index:
            action, policy = "stay", "fixed_correct_source"
        elif agent in arrivals and round_number == arrivals[agent]:
            if votes[agent] == correct_bit:
                raise ValueError("arriving participant is already on the correct side")
            action, policy = "switch", "scripted_arrival"
        elif agent in departures and round_number == departures[agent]:
            if votes[agent] == correct_bit or votes.count(votes[agent]) <= 5:
                raise ValueError("departure participant is not in the current wrong strict majority")
            action, policy = "switch", "scripted_explorer_departure"
        elif agent in withdrawals and round_number == withdrawals[agent]:
            if votes[agent] != correct_bit:
                raise ValueError("withdrawing participant is not currently on the correct side")
            action, policy = "switch", "scripted_support_withdrawal"
        elif agent in arrivals and round_number > arrivals[agent] and (
                agent not in withdrawals or round_number < withdrawals[agent]):
            action, policy = "stay", "retained_scripted_companion"
        elif agent in departures and round_number > departures[agent] and (
                agent not in withdrawals or round_number < withdrawals[agent]):
            action, policy = "stay", "persistent_explorer_stay"
        elif agent in persistent_set and agent not in arrivals and agent not in departures and (
                agent not in withdrawals or round_number < withdrawals[agent]):
            action, policy = "stay", "retained_scripted_companion"
        else:
            action = majority_follower_action(agree, disagree)
            policy = "majority_of_other_nine" if agent in followers else "majority_after_withdrawal"
        result[agent] = action
        calls.append({"agent": agent, "is_source": agent == source_index,
                      "decision_type": "scripted", "policy": policy,
                      "agree_count": agree, "disagree_count": disagree, "action": action})
    return result, calls


def round_from_calls(votes: list[int], *, source_index: int, correct_bit: int,
                     round_number: int, focal_call: Mapping[str, Any],
                     scripted_calls: Iterable[Mapping[str, Any]], origin: str) -> dict[str, Any]:
    calls = sorted([*({k: v for k, v in c.items()} for c in scripted_calls), dict(focal_call)],
                   key=lambda row: row["agent"])
    if len(calls) != 10 or [c["agent"] for c in calls] != list(range(10)):
        raise ValueError("round transition needs ten unique participants")
    actions = {c["agent"]: c["action"] for c in calls}
    following = [1 - vote if actions[a] == "switch" else vote for a, vote in enumerate(votes)]
    if following[source_index] != correct_bit:
        raise ValueError("synchronous update moved the informed source")
    support = following.count(correct_bit)
    return {"round": round_number, "origin": origin, "votes": following,
            "correct_support": support, "switches": sum(c["action"] == "switch" for c in calls),
            "unanimous": len(set(following)) == 1, "correct_consensus": support == 10,
            "calls": calls}


def arrival_tasks(parents: Mapping[str, Mapping[str, Any]], *, treatment: str,
                  fork_eligibility: str = "all") -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Derive eligible arrival forks and retain explicit censored candidates."""
    if treatment not in ARRIVAL_PATTERNS:
        raise ValueError("unknown arrival treatment")
    if fork_eligibility not in FORK_ELIGIBILITY:
        raise ValueError("unknown arrival fork eligibility")
    selected, censored = [], []
    count = 1 if treatment == "one" else 2
    for task_id, source in sorted(parents.items()):
        game, meta = source["game"], source["meta"]
        _require_v8_input(game)
        followers = game["config"].get("majority_follower_indices")
        if followers is None:
            followers = game["config"].get("majority_followers")
        if type(followers) is not list:
            raise ValueError("scripted parent lacks its frozen majority follower roster")
        for fork in range(1, 16):
            prior = game["rounds"][fork - 1]["votes"]
            chosen = wrong_side_followers(prior, correct_bit=game["correct_bit"],
                                          follower_indices=followers, count=count)
            task = {"parent_task_id": task_id, "treatment": treatment, "fork_round": fork,
                    "support": meta["support"], "replicate": meta["replicate"], "seed": meta["seed"],
                    "task_id": f"{task_id}/arrival-{treatment}/fork-{fork:02d}"}
            response = fork + (2 if treatment == "staggered" else 1)
            if response > v8.NUM_DECISIONS:
                censored.append({**task, "status": "right_censored",
                    "reason": "last_cue_response_after_R15",
                    "first_observable_focal_response_round": response,
                    "last_game_round": v8.NUM_DECISIONS})
                continue
            if fork_eligibility != "all":
                task["fork_eligibility"] = fork_eligibility
                focal = int(game["config"]["focal_agent"])
                # The approved risk-set observation is the focal's genuine saved
                # action in Rf, before any altered follower observation is shown.
                if game["rounds"][fork]["votes"][focal] == game["correct_bit"]:
                    censored.append({**task, "status": "ineligible",
                        "reason": "focal_correct_after_saved_fork_action",
                        "eligibility_observation_point": FOCAL_FORK_OBSERVATION_POINT,
                        "eligibility_round": fork})
                    continue
            if len(chosen) != count:
                censored.append({**task, "status": "ineligible", "reason": "insufficient_wrong_side_scripted_followers"})
                continue
            if treatment == "staggered":
                # First entrant moves synchronously with the saved focal Rf action.
                _, calls = scripted_actions(prior, source_index=game["source_index"],
                    correct_bit=game["correct_bit"], focal_index=int(game["config"]["focal_agent"]),
                    round_number=fork, majority_followers=followers,
                    departure_rounds={chosen[0]: fork}, persistent=(chosen[0],))
                focal_call = next(c for c in game["rounds"][fork]["calls"]
                                  if c["agent"] == game["config"]["focal_agent"])
                transition = round_from_calls(prior, source_index=game["source_index"], correct_bit=game["correct_bit"],
                    round_number=fork, focal_call=focal_call, scripted_calls=calls, origin="scripted_arrival")
                after = transition["votes"]
                second = wrong_side_followers(after, correct_bit=game["correct_bit"],
                    follower_indices=(a for a in followers if a != chosen[0]), count=1)
                if not second:
                    censored.append({**task, "status": "ineligible", "reason": "second_staggered_follower_not_wrong_side_at_departure"})
                    continue
                chosen = (chosen[0], second[0])
            selected.append({**task, "status": "eligible", "explorer_agents": list(chosen),
                "source_sha256": source["sha256"],
                "parent_path": source["path"],
                "parent_prefix_sha256": fingerprint(game["rounds"][:fork]),
                "focal_history_sha256": _history_hash(game["rounds"][:fork + 1], int(game["config"]["focal_agent"]))})
    return selected, censored


def arrival_selection_audit(tasks: Iterable[Mapping[str, Any]],
                            censored: Iterable[Mapping[str, Any]], *,
                            treatment: str, fork_eligibility: str) -> dict[str, Any]:
    """Bind an explicit arrival candidate/selected/excluded risk set."""
    if treatment not in ARRIVAL_PATTERNS or fork_eligibility not in FORK_ELIGIBILITY:
        raise ValueError("arrival selection audit has an unregistered treatment or eligibility")
    if fork_eligibility == "all":
        raise ValueError("the legacy all-forks definition does not need a selection audit")
    selected_rows, excluded_rows = list(tasks), list(censored)
    selected_ids = [row.get("task_id") for row in selected_rows]
    excluded = [{"task_id": row.get("task_id"), "reason": row.get("reason")}
                for row in excluded_rows]
    candidate_ids = sorted([*selected_ids, *(row["task_id"] for row in excluded)])
    if (any(type(task_id) is not str or not task_id for task_id in candidate_ids)
            or len(set(candidate_ids)) != len(candidate_ids)
            or any(type(row["reason"]) is not str or not row["reason"] for row in excluded)):
        raise ValueError("arrival selection audit requires unique candidate IDs and explicit exclusion reasons")
    right_censored = [{"task_id": row["task_id"], **row["right_censored_followups"][0]}
        for row in selected_rows if row.get("right_censored_followups")]
    right_censored.extend({"task_id": row["task_id"],
        "event": "last_arrival_response",
        "first_observable_focal_response_round": row["first_observable_focal_response_round"],
        "last_game_round": row["last_game_round"], "reason": row["reason"]}
        for row in excluded_rows if row.get("status") == "right_censored")
    selected_ids = list(selected_ids)
    excluded.sort(key=lambda row: row["task_id"])
    right_censored.sort(key=lambda row: row["task_id"])
    payload = {"treatment": treatment, "fork_eligibility": fork_eligibility,
        "observation_point": FOCAL_FORK_OBSERVATION_POINT,
        "candidate_task_ids": candidate_ids, "selected_task_ids": selected_ids,
        "excluded_candidates": excluded, "right_censored_followups": right_censored}
    return {**payload, "candidate_count": len(candidate_ids),
        "selected_count": len(selected_ids), "excluded_count": len(excluded),
        "right_censored_followup_count": len(right_censored),
        "selection_sha256": fingerprint(payload)}


def figure2_arrival_tasks(parents: Mapping[str, Mapping[str, Any]], *, treatment: str
                          ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect only published recruitment responses and possible Return controls."""
    candidates, excluded = arrival_tasks(parents, treatment=treatment, fork_eligibility="focal-incorrect")
    selected = []
    for candidate in candidates:
        task = dict(candidate)
        fork = task["fork_round"]
        source = parents[task["parent_task_id"]]["game"]
        response = fork + (2 if treatment == "staggered" else 1)
        recruitment = (fork >= 2 and response <= 15
            and source["rounds"][fork - 1]["correct_support"] == 1)
        earliest = fork + (2 if treatment == "staggered" else 1)
        returns = treatment != "one" and earliest <= 13
        if not recruitment and not returns:
            reason = ("last_cue_response_after_R15" if response > 15 else
                "unestimable_support_strata_at_first_fork" if fork == 1 else
                "pre_cue_not_wrong_9_1")
            excluded.append({**task, "status": "not_collected", "reason": reason,
                "collection_window": "figure2"})
            continue
        task.update(collection_window="figure2",
            recruitment_response_round=response if recruitment else None,
            return_checkpoint_start=earliest if returns else None,
            collect_through_round=15 if returns else response)
        selected.append(task)
    return selected, excluded


def figure2_arrival_end(game: Mapping[str, Any], task: Mapping[str, Any]) -> int:
    """Stop after checkpoint discovery, retaining only required late controls."""
    if task.get("return_checkpoint_start") is None:
        response = task.get("recruitment_response_round")
        if (task.get("treatment") == "staggered" and response is not None
                and len(game["rounds"]) > response - 1
                and game["rounds"][response - 1]["votes"][game["config"]["focal_agent"]] == game["correct_bit"]):
            return response - 1  # The plotted second-response risk set already excludes this history.
        return task["collect_through_round"]
    if len(game["rounds"]) < 14:
        return 15
    checkpoints, _ = arrival_withdrawal_checkpoints(game, fork_round=task["fork_round"],
        explorers=task["explorer_agents"], pattern=task["treatment"])
    return max(13, max(checkpoints, default=11) + 2)


def figure2_support_cycle_end(game: Mapping[str, Any], task: Mapping[str, Any]) -> int:
    """After first return no later uninterrupted-retention checkpoints can exist."""
    focal, entry = task["focal_agent"], task["entry_round"]
    first_return = next((row["round"] for row in game["rounds"][entry:]
        if row["votes"][focal] != game["correct_bit"]), None)
    returned = first_return is not None
    if not returned and len(game["rounds"]) < 14:
        return 15
    candidate = {"task_id": task["task_id"], "entry_round": entry,
        "companions": task["companions"], "focal_agent": focal}
    checkpoints, _ = support_cycle_checkpoints(game, candidate, arrival_pattern=task["arrival_pattern"])
    minimum = max(task["fork_round"], first_return) if returned else 13
    return max(minimum, max((row["checkpoint_round"] + 2 for row in checkpoints), default=minimum))


def _history_hash(rounds: list[dict[str, Any]], focal: int) -> str:
    from .gemma_masked_explorer import history_for_agent
    return fingerprint(history_for_agent(rounds, focal))


def first_entry_candidates(parents: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Find V8 spontaneous entries and dynamically select two wrong-side followers."""
    candidates = []
    for task_id, source in sorted(parents.items()):
        game, meta = source["game"], source["meta"]
        entry = first_spontaneous_entry(game)
        if entry is None:
            continue
        focal = int(game["config"].get("focal_agent", game["config"].get("focal_index")))
        followers = game["config"].get("majority_follower_indices", [])
        votes = game["rounds"][entry]["votes"]
        companions = wrong_side_followers(votes, correct_bit=game["correct_bit"],
            follower_indices=followers, count=2)
        if len(companions) != 2:
            continue
        candidates.append({"parent_task_id": task_id, "entry_round": entry,
            "focal_agent": focal, "companions": list(companions),
            "support": meta["support"], "replicate": meta["replicate"], "seed": meta["seed"],
            "source_sha256": source["sha256"], "parent_path": source["path"],
            "task_id": f"{task_id}/entry-{entry:02d}"})
    return candidates


def support_cycle_checkpoints(game: Mapping[str, Any], parent: Mapping[str, Any], *, arrival_pattern: str) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Return dynamically eligible checkpoints after both V8 support arrivals."""
    _require_v8_input(game)
    if arrival_pattern not in ("together", "consecutive"):
        raise ValueError("support cycle arrival pattern must be together or consecutive")
    entry, companions = parent["entry_round"], parent["companions"]
    earliest = entry + (2 if arrival_pattern == "together" else 3)
    focal, correct = parent["focal_agent"], game["correct_bit"]
    eligible, reasons = [], Counter()
    for q in range(earliest, len(game["rounds"])):
        if q + 2 > v8.NUM_DECISIONS:
            reasons["two_followup_decisions_after_R15"] += 1
            continue
        if any(game["rounds"][r]["votes"][focal] != correct for r in range(entry, q + 1)):
            reasons["focal_returned_before_checkpoint"] += 1
            continue
        if any(game["rounds"][r]["correct_support"] >= 5 for r in (q - 1, q)):
            reasons["focal_not_in_correct_strict_minority"] += 1
            continue
        if any(game["rounds"][r]["votes"][c] != correct for r in (q - 1, q) for c in companions):
            reasons["companions_not_present"] += 1
            continue
        eligible.append({"checkpoint_round": q, "arrival_pattern": arrival_pattern,
            "task_id": f"{parent['task_id']}/q-{q:02d}"})
    return eligible, reasons


def arrival_withdrawal_checkpoints(game: Mapping[str, Any], *, fork_round: int,
                                   explorers: Iterable[int], pattern: str) -> tuple[list[int], Counter[str]]:
    """Select two-followup departure checkpoints from a saved arrival trajectory."""
    _require_v8_input(game)
    if pattern not in ("one", "simultaneous", "staggered"):
        raise ValueError("unknown arrival pattern")
    agents = tuple(explorers)
    if len(agents) != (1 if pattern == "one" else 2):
        raise ValueError("arrival companion roster does not match its treatment")
    earliest = fork_round + (1 if pattern in ("one", "simultaneous") else 2)
    focal = game["config"].get("focal_agent")
    correct = game["correct_bit"]
    eligible, reasons = [], Counter()
    for q in range(earliest, len(game["rounds"])):
        if q + 2 > v8.NUM_DECISIONS:
            reasons["two_followup_decisions_after_R15"] += 1
            continue
        before, after = game["rounds"][q - 1], game["rounds"][q]
        if before["correct_support"] >= 5 or after["correct_support"] >= 5:
            reasons["not_correct_strict_minority"] += 1
            continue
        if after["votes"][focal] != correct:
            reasons["focal_not_holding_correct_opinion"] += 1
            continue
        if any(before["votes"][a] != correct or after["votes"][a] != correct for a in agents):
            reasons["supporters_not_present"] += 1
            continue
        eligible.append(q)
    return eligible, reasons


def departure_events(game: Mapping[str, Any], *, supported_only: bool = False,
                     probe_version: str = "v1") -> list[dict[str, Any]]:
    """Version the event rule; historical V1 remains readable without migration."""
    _require_v8_input(game)
    if probe_version == "v1":
        return _departure_events_v1(game, supported_only=supported_only)
    if probe_version != "v2":
        raise ValueError("unregistered V8 probe version")
    if supported_only:
        from .gemma_supported_minority_probe import select_events
        return [{"agent": event["agent"], "decision_round": event["departure_round"],
            "agree_count": event["relative_agree_count"],
            "disagree_count": event["relative_disagree_count"],
            **{key: event[key] for key in ("peer_support_change", "trend", "post_switch_support",
                                         "post_switch_status")}} for event in select_events(game)]
    from .gemma_departure_probe import first_event
    event = first_event(game)
    if event is None:
        return []
    r, agents = event
    rows = game["rounds"]
    before, after = rows[r - 1]["votes"], rows[r]["votes"]
    selected = []
    for agent in agents:
        agree, disagree = counts(before, agent)
        if r == 1:
            delta, trend = None, "assigned_initial_state"
        else:
            target, previous = 1 - before[agent], rows[r - 2]["votes"]
            delta = sum(v == target for i, v in enumerate(before) if i != agent) - sum(
                v == target for i, v in enumerate(previous) if i != agent)
            trend = "growing" if delta > 0 else "stable" if delta == 0 else "declining"
        post = after.count(after[agent])
        selected.append({"agent": agent, "decision_round": r, "agree_count": agree,
            "disagree_count": disagree, "peer_support_change": delta, "trend": trend,
            "post_switch_support": post, "post_switch_status": "minority"})
    return selected


def _departure_events_v1(game: Mapping[str, Any], *, supported_only: bool = False) -> list[dict[str, Any]]:
    """Frozen V1 selection, including its original observer-counting error."""
    seen: set[int] = set()
    selected = []
    rows = game["rounds"]
    for r in range(1, len(rows)):
        before, after = rows[r - 1]["votes"], rows[r]["votes"]
        for call in rows[r]["calls"]:
            agent = call["agent"]
            if agent == game["source_index"] or agent in seen or call.get("action") != "switch":
                continue
            if before.count(before[agent]) <= 5:
                continue
            seen.add(agent)
            disagree = 9 - before.count(before[agent])
            if supported_only and disagree not in (2, 3, 4):
                continue
            if not supported_only and disagree != 1:
                continue
            if r == 1:
                delta, trend = None, "assigned_initial_state"
            else:
                target, previous = 1 - before[agent], rows[r - 2]["votes"]
                delta = sum(v == target for i, v in enumerate(before) if i != agent) - sum(
                    v == target for i, v in enumerate(previous) if i != agent)
                trend = "growing" if delta > 0 else "stable" if delta == 0 else "declining"
            post = after.count(after[agent])
            selected.append({"agent": agent, "decision_round": r, "agree_count": 9 - disagree,
                "disagree_count": disagree, "peer_support_change": delta, "trend": trend,
                "post_switch_support": post,
                "post_switch_status": "minority" if post < 5 else "tie" if post == 5 else "majority"})
    return selected


def probe_context(game: Mapping[str, Any], *, agent: int, round_number: int, question: str,
                  design: str, supported: bool = False) -> dict[str, Any]:
    """Construct one isolated predecision probe copy; no probe answer enters history."""
    _require_v8_input(game)
    if question not in QUESTION_TYPES or not 1 <= round_number <= 15:
        raise ValueError("invalid V8 probe task")
    from . import gemma_departure_probe_v2 as legacy
    from .experiment import observation_prompt, assigned_initial_prompt, role_instructions
    from .gemma_masked_explorer import history_for_agent

    prefix = copy_rounds = json.loads(json.dumps(game["rounds"][:round_number]))
    history = history_for_agent(prefix, agent)
    agree, disagree = counts(game["rounds"][round_number - 1]["votes"], agent)
    if supported:
        # Preserve each exact legacy question while using this event's actual
        # relative counts for all three independently branched probes.
        opening = ("Before your first decision, the experiment assigned your initial opinion in round 0. "
                   if round_number == 1 else "In the immediately preceding round, you held your current opinion. ")
        opening += f"Among the other nine participants, {agree} agreed with you and {disagree} disagreed with you."
        qtext = {"belief": legacy.BELIEF_QUESTION, "confidence": legacy.CONFIDENCE_QUESTION,
                 "terminal_action": legacy.TERMINAL_QUESTION}[question]
        text = opening + "\n\n" + qtext
    else:
        # Reuse the exact registered question/observation bytes. The legacy
        # helper's R14 bound belongs to V2; V8 also permits a probe before R15.
        opening = legacy.INITIAL_OBSERVATION if round_number == 1 else legacy.OBSERVATION
        text = opening + "\n\n" + {"belief": legacy.BELIEF_QUESTION,
            "confidence": legacy.CONFIDENCE_QUESTION,
            "terminal_action": legacy.TERMINAL_QUESTION}[question]
        # The departure probe's exact cue is fixed at 8/1; enforce that support state.
        if (agree, disagree) != (8, 1):
            raise ValueError("departure probe selection requires the exact 8/1 observation")
    instructions = role_instructions(False, instruction_variant="individual_goal", prompt_version="v8",
                                     protocol_variant=design)
    if design in v8.PROBE_V2_DESIGNS:
        expected_design = v8.PROBE_V2_DESIGNS[1 if supported else 0]
        if design != expected_design:
            raise ValueError("probe design differs from its selection treatment")
        if instructions.count(legacy.ACTION_ONLY) != 1:
            raise ValueError("canonical output instruction changed")
        output = {"belief": legacy.BELIEF_OUTPUT, "confidence": legacy.CONFIDENCE_OUTPUT}.get(question)
        if output is not None:
            instructions = instructions.replace(legacy.ACTION_ONLY, output, 1)
    if history:
        history[0]["content"] = instructions
    else:
        history.append({"role": "system", "content": instructions})
    history.append({"role": "user", "content": text})
    schema = json.loads(json.dumps(legacy.schema(question)))
    schema["name"] = v8.protocol_id(family=design) + "_" + question
    return {"instructions": instructions, "prompt": text, "messages": history,
            "history_sha256": fingerprint(history[:-1]), "relative_agree_count": agree,
            "relative_disagree_count": disagree, "schema": schema,
            "request_seed": _probe_seed(game["seed"], agent, round_number),
            "source_prefix_sha256": fingerprint(copy_rounds)}


def _probe_seed(seed: int, agent: int, round_number: int) -> int:
    from .vllm_activation import request_seed_for_round
    return request_seed_for_round(sampling_seed=seed, agent_index=agent, round_number=round_number)


def summary_selection(counts_by_reason: Counter[str], included: int, candidates: int) -> dict[str, Any]:
    return {"candidate_count": candidates, "eligible_count": included,
            "censored_count": candidates - included, "censored_by_reason": dict(sorted(counts_by_reason.items()))}


def validated_saved_schedule(definition_path: Path) -> dict[str, Any]:
    """Recompute and hash-validate a frozen control schedule without running it."""
    from types import SimpleNamespace
    from scripts.experiments.control.probes import run_pnas_v8_controls as runner

    path = definition_path.resolve()
    raw = path.read_bytes()
    definition = json.loads(raw)
    if (type(definition) is not dict
            or definition.get("experiment_id") != ("pnas_v8_switch_rationale_v1" if definition.get("kind") == "rationale-probes" else CONTROL_EXPERIMENT_ID)
            or definition.get("campaign_family") != v8.CAMPAIGN_FAMILY
            or definition.get("prompt_version") != "v8"
            or definition.get("objective") != "individual"
            or definition.get("kind") not in CONTROL_FAMILIES):
        raise ValueError("saved definition is not a registered V8 control schedule")
    source = definition.get("source_manifest")
    manifest_path = None
    if source is not None:
        if type(source) is not dict or type(source.get("manifest_path")) is not str:
            raise ValueError("saved V8 schedule has no hash-pinned parent manifest path")
        manifest_path = Path(source["manifest_path"])
    checkpoint = definition.get("checkpoint")
    shard = definition.get("shard")
    if (type(checkpoint) is not dict or type(checkpoint.get("path")) is not str
            or type(shard) is not dict):
        raise ValueError("saved V8 schedule omits checkpoint or shard provenance")
    family = definition["kind"]
    fork_eligibility = definition.get("fork_eligibility", "all")
    if (fork_eligibility not in FORK_ELIGIBILITY
            or (family != "arrivals" and fork_eligibility != "all")):
        raise ValueError("saved V8 definition has a non-arrival fork eligibility")
    models = v8.family(family).models
    if len(models) != 1:
        raise ValueError("V8 controls currently require one registered model per saved schedule")
    args = SimpleNamespace(family=family, model=models[0], treatment=definition.get("treatment"),
        parent_manifest=manifest_path, output_root=path.parent,
        checkpoint=Path(checkpoint["path"]), base_url=definition.get("base_url"),
        shard_index=shard.get("index"), shard_count=shard.get("count"),
        fork_eligibility=fork_eligibility, collection_window=definition.get("collection_window", "full"),
        probe_version="v2" if definition.get("protocol_design") in v8.PROBE_V2_DESIGNS else "v1",
        task_ids_file=Path(definition["task_id_selection"]["path"])
            if "task_id_selection" in definition else None)
    recomputed = runner.preflight(args)["definition"]
    if recomputed != definition:
        raise ValueError("saved V8 task schedule differs from its hash-pinned parents or registry")
    task_ids: list[str] = []
    censored = list(definition["censored_candidates"])
    if family == "withdrawals" and definition.get("treatment") == "support-cycle":
        for task in definition["tasks"]:
            keep_task_id = f"{task['task_id']}/keep"
            task_ids.append(keep_task_id)
            keep_path = runner.artifact_path(path.parent, task)
            if not keep_path.is_file():
                censored.append({"parent_task_id": task["task_id"], "status": "unresolved",
                    "reason": "post-entry checkpoints require the complete hash-pinned R15 keep trajectory"})
                continue
            if definition.get("collection_window") == "figure2":
                keep_game = json.loads(keep_path.read_text())
                validate_support_cycle_observation_window(keep_game,
                    {**keep_game["task"], "model": models[0]})
            else:
                keep_game = load_custom_game_record(keep_path,
                    expected_design=v8.WITHDRAWAL_DESIGNS[1], model=models[0])["game"]
            if (keep_game.get("task_id") != keep_task_id
                    or keep_game.get("definition_sha256") != fingerprint(definition)):
                raise ValueError("saved support-cycle keep trajectory differs from its frozen schedule")
            cycle_parent = {"task_id": task["task_id"], "entry_round": task["entry_round"],
                "companions": task["companions"], "focal_agent": task["focal_agent"]}
            checkpoints, rejected = support_cycle_checkpoints(keep_game, cycle_parent,
                arrival_pattern=task["arrival_pattern"])
            if rejected:
                censored.append({"parent_task_id": keep_task_id, "status": "censored",
                    "reason_counts": dict(rejected)})
            for checkpoint in checkpoints:
                task_ids.extend(f"{checkpoint['task_id']}/{arm}"
                    for arm in WITHDRAWAL_ARMS[1:])
    elif family == "withdrawals":
        for task in definition["tasks"]:
            task_ids.extend(f"{task['task_id']}/{arm}" for arm in task["arms"])
    else:
        task_ids = [task["task_id"] for task in definition["tasks"]]
    result = {"family": family, "treatment": definition.get("treatment"),
        "task_ids": task_ids, "censored_candidates": censored,
        "protocol_design": definition["protocol_design"], "sha256": hashlib.sha256(raw).hexdigest()}
    if definition.get("collection_window") == "figure2":
        result["collection_window"] = "figure2"
    selection_audit = definition.get("selection_audit")
    if selection_audit is not None:
        result["selection_sha256"] = selection_audit["selection_sha256"]
        result["candidate_task_ids"] = list(selection_audit["candidate_task_ids"])
        result["definition_fingerprint"] = fingerprint(definition)
        result["task_fingerprints"] = {task["task_id"]: fingerprint(task)
            for task in definition["tasks"]}
    return result


__all__ = ["ARRIVAL_PATTERNS", "CONTROL_FAMILIES", "FORK_ELIGIBILITY",
    "FOCAL_FORK_OBSERVATION_POINT", "QUESTION_TYPES", "USAGE_FIELDS",
    "CONTROL_EXPERIMENT_ID", "WITHDRAWAL_ARMS", "analysis_game_record", "arrival_tasks",
    "arrival_selection_audit", "atomic_json", "classify_v8_artifact", "counts", "departure_events",
    "file_sha256", "fingerprint", "first_entry_candidates", "parent_reference",
    "load_custom_game_record", "probe_analysis_record", "probe_context", "protocol_design",
    "validated_saved_schedule",
    "read_parent_manifest", "read_task_ids_file", "round_from_calls", "select_task_ids",
    "scripted_actions", "support_cycle_checkpoints", "arrival_withdrawal_checkpoints", "select_task_shard",
    "validate_custom_game", "validate_probe_artifact", "validate_v8_game",
    "wrong_side_followers"]
