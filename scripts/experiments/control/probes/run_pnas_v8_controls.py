"""Write-free preflight or execute a retained PNAS V8 control family.

This adapter never starts a server and never calls an external API.  A live
run requires an already-started loopback vLLM endpoint and a Slurm allocation.
Parent histories are accepted only from a V8 input manifest with matching file
hashes and game identity.
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from dataclasses import asdict, replace
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any, Mapping
from urllib.parse import urlparse

from consensus_dynamics import pnas_individual_v8 as v8
from consensus_dynamics import pnas_v8_controls as controls
from consensus_dynamics.core import ExperimentError
from consensus_dynamics.experiment import assigned_initial_prompt, majority_follower_action, observation_prompt, rules_for_instruction_variant, role_instructions
from consensus_dynamics.gemma_masked_explorer import history_for_agent
from consensus_dynamics.open_weight_campaign import serving_config_for_model, serving_profile_metadata
from consensus_dynamics.open_weight_sampling import resolve_sampling
from consensus_dynamics.pseudocode_transport import check_vllm_server_health
from consensus_dynamics.vllm import VLLMStaySwitchClient
from consensus_dynamics.vllm_activation import request_seed_for_round
from consensus_dynamics.vllm_model_registry import VLLM_MODEL_SPECS
from scripts.experiments.control.probes._fixed_majority_runtime import (
    apply_focal_action, build_fixed_majority_design, prepare_round,
)

MODEL_KEY = "gemma4-31b"
SPEC = VLLM_MODEL_SPECS[MODEL_KEY]
EXPERIMENT_ID = "pnas_individual_v8_controls_v1"
FAMILY_OUTPUTS = {
    "scripted-parents": "scripted-parents",
    "fixed-shadow": "fixed-shadow",
    "arrivals": "arrivals",
    "withdrawals": "withdrawals",
    "belief-probes": "belief-probes",
    "rationale-probes": "rationale-probes",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=controls.CONTROL_FAMILIES, required=True)
    p.add_argument("--model", default=MODEL_KEY)
    p.add_argument("--condition", "--treatment", dest="treatment",
        choices=("single", "simultaneous", "consecutive", "support-cycle", "sweep",
                 "withdraw-one", "departure", "supported"))
    p.add_argument("--fork-eligibility", choices=controls.FORK_ELIGIBILITY, default="all",
        help="arrival risk set; focal-incorrect checks the saved focal vote after Rf action")
    p.add_argument("--collection-window", choices=controls.COLLECTION_WINDOWS, default="full",
        help="figure2 collects only plotted response windows and required Return control histories")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true", help="validate inputs and schedule without writing or connecting")
    mode.add_argument("--run", action="store_true", help="execute against an already running loopback vLLM server")
    p.add_argument("--parent-manifest", type=Path)
    p.add_argument("--task-ids-file", type=Path,
        help="nonempty JSON array of exact fixed-shadow or probe question task IDs")
    p.add_argument("--probe-version", choices=("v1", "v2"), default="v2",
        help="explicitly select V2 for corrected event rules and question output instructions")
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--campaign-tag", default="pnas-v8-controls-dryrun")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--job-id", default=os.environ.get("SLURM_JOB_ID", "manual"))
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    args = p.parse_args(argv)
    if args.model != MODEL_KEY:
        raise ValueError("the retained V8 control adapters are registered for Gemma4-31B only")
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("shard index/count is invalid")
    if args.family != "fixed-shadow" and (args.shard_index != 0 or args.shard_count != 1):
        raise ValueError("only the registered fixed-shadow family supports task sharding")
    _check_task_id_selection(args)
    expected_treatments = {
        "scripted-parents": (None,), "fixed-shadow": (None,),
        "arrivals": ("single", "simultaneous", "consecutive"),
        "withdrawals": ("support-cycle", "sweep", "withdraw-one"),
        "belief-probes": ("departure", "supported"),
        "rationale-probes": ("departure", "supported"),
    }[args.family]
    if args.treatment not in expected_treatments:
        raise ValueError(f"--family {args.family} requires --treatment in {expected_treatments}")
    if args.fork_eligibility != "all" and args.family != "arrivals":
        raise ValueError("--fork-eligibility focal-incorrect is valid only for arrivals")
    _check_collection_window(args)
    if args.family == "scripted-parents" and args.parent_manifest is not None:
        raise ValueError("scripted-parent generation has no upstream parent manifest")
    if args.family != "scripted-parents" and args.parent_manifest is None:
        raise ValueError("this family requires a V8 --parent-manifest")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,95}", args.campaign_tag) or "v8" not in args.campaign_tag.split("-"):
        raise ValueError("campaign tag must contain a v8 component and use lowercase tag characters")
    parsed = urlparse(args.base_url)
    if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("V8 control runner accepts only an existing loopback vLLM endpoint")
    if args.run and not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("live Gemma controls must run inside their approved Slurm allocation")
    if args.checkpoint is None:
        from scripts.experiments.pipelines.run_pnas_individual_v8_local import _default_model_path
        args.checkpoint = _default_model_path(MODEL_KEY)
    args.output_root = args.output_root.resolve()
    args.checkpoint = args.checkpoint.resolve()
    return args


def checkpoint_provenance(path: Path) -> dict[str, Any]:
    """Use the shared V8 runner's registered snapshot validation for controls."""
    from scripts.experiments.pipelines.run_pnas_individual_v8_local import _validate_snapshot
    if path.name != SPEC.model_dir:
        raise ValueError("control checkpoint directory does not match the registered Gemma4-31B path")
    revision, hashes = _validate_snapshot(path)
    if SPEC.checkpoint_revision is not None and revision != SPEC.checkpoint_revision:
        raise ValueError("control checkpoint revision differs from the registered model revision")
    return {"path": str(path.resolve()), "revision": revision,
            "metadata_sha256": hashes}


def serving_metadata(*, parallel_games: int) -> dict[str, Any]:
    from consensus_dynamics.gemma_scripted_explorer import SERVING_PROFILE
    from consensus_dynamics.gemma_masked_explorer import SERVING_PROFILE as SERIAL_PROFILE

    profile = SERVING_PROFILE if parallel_games == 20 else SERIAL_PROFILE
    config = replace(serving_config_for_model(MODEL_KEY), profile_id=profile,
                     parallel_games=parallel_games, max_num_seqs=10)
    resolved = resolve_sampling(MODEL_KEY, "model_recommended")
    return {**serving_profile_metadata(MODEL_KEY), **asdict(config),
            "sampling": resolved.parameters.request_parameters(),
            "sampling_provenance": asdict(resolved)}


class _ProbeActionClient(VLLMStaySwitchClient):
    """Bind the terminal probe's schema without mutating the shared game schema."""

    def __init__(self, *, action_schema, **kwargs):
        super().__init__(**kwargs)
        self._probe_action_schema = json.loads(json.dumps(action_schema))

    def _response_format(self):
        return {"type": "json_schema", "json_schema": {
            key: self._probe_action_schema[key] for key in ("name", "strict", "schema")}}


def client_for(base_url: str, *, seed: int, agent: int, action_schema=None):
    sampling = resolve_sampling(MODEL_KEY, "model_recommended").parameters.request_parameters()
    client_type = VLLMStaySwitchClient if action_schema is None else _ProbeActionClient
    schema_args = {} if action_schema is None else {"action_schema": action_schema}
    return client_type(base_url=base_url, model=SPEC.served_model, **schema_args,
        sampling_seed=seed, agent_index=agent, **sampling,
        max_output_tokens=SPEC.max_output_tokens, thinking=SPEC.thinking,
        thinking_interface=SPEC.thinking_interface, thinking_token_budget=SPEC.thinking_token_budget,
        reasoning_effort=SPEC.reasoning_effort, preserve_reasoning_history=True,
        instruction_transport=SPEC.instruction_transport)


def _task_seeds() -> dict[int, int]:
    return {i + 1: seed for i, seed in enumerate(v8.seeds_for_family("scripted-parents"))}


def scripted_parent_tasks() -> list[dict[str, Any]]:
    seeds = _task_seeds()
    return [{"task_id": f"support-{support:02d}/rep-{replicate:02d}",
             "support": support, "replicate": replicate, "seed": seeds[replicate],
             "model": MODEL_KEY}
            for replicate in sorted(seeds) for support in v8.SUPPORTS]


def input_manifest(args) -> tuple[dict[str, Any] | None, dict[str, dict[str, Any]]]:
    if args.family == "scripted-parents":
        return None, {}
    if args.family == "fixed-shadow":
        kind, design = "baseline", v8.BASELINE_DESIGN
    elif args.family == "arrivals":
        kind, design = "scripted-parents", v8.PARENT_DESIGN
    elif args.family in ("belief-probes", "rationale-probes"):
        if args.treatment == "departure":
            kind, design = "baseline", v8.BASELINE_DESIGN
        else:
            kind, design = "baseline", v8.BASELINE_DESIGN
    else:
        if args.treatment == "support-cycle":
            kind, design = "scripted-parents", v8.PARENT_DESIGN
        else:
            # The manifest binds each trajectory's registered V8 arrival design.
            kind, design = "arrivals", tuple(v8.ARRIVAL_DESIGNS)
    if (getattr(args, "collection_window", "full") == "figure2"
            and args.family == "withdrawals" and args.treatment == "sweep"):
        manifest, records = controls.read_arrival_window_manifest(args.parent_manifest)
    else:
        manifest, records = controls.read_parent_manifest(args.parent_manifest,
            expected_kind=kind, expected_design=design, expected_models=(MODEL_KEY,))
    return {**manifest, "manifest_path": str(args.parent_manifest.resolve())}, records


def expected_support_schedule(family: str, treatment: str | None) -> set[int]:
    if family == "scripted-parents":
        return set(v8.SUPPORTS)
    if family == "fixed-shadow":
        return set(v8.SUPPORTS)
    if family == "arrivals":
        return set(v8.SUPPORTS)
    return set(v8.SUPPORTS)


def planned_generated_calls(family: str, treatment: str | None,
                           tasks: list[dict[str, Any]]) -> int | None:
    if family == "scripted-parents":
        return (v8.NUM_ROUNDS - 1) * len(tasks)
    if family == "fixed-shadow":
        return (v8.NUM_ROUNDS - 1) * 9 * len(tasks)
    if family == "arrivals":
        return sum(row.get("collect_through_round", (v8.NUM_ROUNDS - 1)) - row["fork_round"] for row in tasks)
    if family in ("belief-probes", "rationale-probes"):
        return len(tasks)
    if family == "withdrawals" and treatment != "support-cycle":
        return sum(((v8.NUM_ROUNDS - 1) - row["checkpoint_round"] if treatment == "withdraw-one"
                    else sum(2 if arm != "withdraw_consecutive" else 1 for arm in row["arms"]))
                   for row in tasks)
    # Post-entry checkpoints become observable only after the full fresh
    # keep-support trajectory is saved, so a fixed pre-run call count would be
    # an invented target.
    return None


def derive_tasks(args, parents: Mapping[str, Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if args.family == "scripted-parents":
        return scripted_parent_tasks(), []
    if args.family == "fixed-shadow":
        tasks = []
        for task_id, parent in sorted(parents.items()):
            game = parent["game"]
            for focal in range(10):
                if focal == game["source_index"]:
                    continue
                tasks.append({"task_id": f"{task_id}/shadow-focal-{focal:02d}",
                    "source_task_id": task_id, "focal_agent": focal,
                    "shadow_opinion": game["rounds"][0]["votes"][focal],
                    "support": parent["meta"]["support"], "replicate": parent["meta"]["replicate"],
                    "seed": parent["meta"]["seed"], "source_sha256": parent["sha256"],
                    "model": MODEL_KEY})
        return tasks, []
    if args.family == "arrivals":
        assert args.treatment is not None
        treatment = {"single": "one", "consecutive": "staggered"}.get(args.treatment, args.treatment)
        selected, censored = (controls.figure2_arrival_tasks(parents, treatment=treatment)
            if getattr(args, "collection_window", "full") == "figure2" else
            controls.arrival_tasks(parents, treatment=treatment,
                fork_eligibility=getattr(args, "fork_eligibility", "all")))
        for task in selected:
            task["requested_treatment"] = args.treatment
            task["model"] = MODEL_KEY
        return selected, censored
    if args.family == "rationale-probes":
        from consensus_dynamics import pnas_v8_rationale as rationale
        return rationale.derive_tasks(parents, args.treatment), []
    if args.family == "belief-probes":
        tasks = []
        supported = args.treatment == "supported"
        for task_id, parent in sorted(parents.items()):
            game = parent["game"]
            events = controls.departure_events(game, supported_only=supported,
                probe_version=getattr(args, "probe_version", "v1"))
            for event in events:
                for question in controls.QUESTION_TYPES:
                    tasks.append({**event, "parent_task_id": task_id, "question": question,
                        "treatment": args.treatment,
                        "support": parent["meta"]["support"], "replicate": parent["meta"]["replicate"],
                        "seed": parent["meta"]["seed"], "source_sha256": parent["sha256"],
                        "model": MODEL_KEY,
                        "task_id": f"{task_id}/agent-{event['agent']:02d}/r-{event['decision_round']:02d}/{question}"})
        return tasks, []
    if args.family == "withdrawals":
        tasks = []
        if args.treatment == "support-cycle":
            candidates = controls.first_entry_candidates(parents)
            censored = []
            selected_ids = {row["parent_task_id"] for row in candidates}
            for parent_id, parent in sorted(parents.items()):
                if parent_id in selected_ids:
                    continue
                game = parent["game"]
                entry = controls.first_spontaneous_entry(game)
                reason = "no_spontaneous_strict_minority_entry" if entry is None else "fewer_than_two_wrong_side_supporters"
                censored.append({"parent_task_id": parent_id, "entry_round": entry,
                                 "status": "censored", "reason": reason})
            for event in candidates:
                for pattern in ("together", "consecutive"):
                    if event["entry_round"] + (2 if pattern == "together" else 3) > v8.NUM_ROUNDS - 3:
                        censored.append({"parent_task_id": event["parent_task_id"],
                            "arrival_pattern": pattern, "status": "not_collected",
                            "reason": "no_two_followup_checkpoint_within_R15"})
                        continue
                    tasks.append({**event, "task_id": f"{event['task_id']}/{pattern}",
                        "parent_task_id": event["parent_task_id"], "arrival_pattern": pattern,
                        "kind": "support-cycle-parent"})
            return tasks, censored
        censored = []
        for task_id, parent in sorted(parents.items()):
            game = parent["game"]
            source_task = game.get("task", {})
            pattern = source_task.get("treatment")
            explorers = source_task.get("explorer_agents", [])
            fork = source_task.get("fork_round")
            if pattern not in controls.ARRIVAL_PATTERNS or type(fork) is not int:
                censored.append({"source_task_id": task_id, "status": "censored",
                                 "reason": "arrival_parent_missing_registered_fork_metadata"})
                continue
            checkpoints, reasons = controls.arrival_withdrawal_checkpoints(game, fork_round=fork,
                explorers=explorers, pattern=pattern)
            for q in checkpoints:
                arms = ("withdraw_one",) if args.treatment == "withdraw-one" or len(explorers) == 1 else (
                    "withdraw_one", "withdraw_both", "withdraw_consecutive")
                tasks.append({"task_id": f"{task_id}/withdrawal-q-{q:02d}",
                    "source_task_id": task_id, "checkpoint_round": q, "focal_agent": game["config"]["focal_agent"],
                    "companions": list(explorers), "arrival_pattern": pattern, "fork_round": fork,
                    "arms": list(arms), "support": parent["meta"]["support"],
                    "replicate": parent["meta"]["replicate"], "seed": parent["meta"]["seed"],
                    "source_sha256": parent["sha256"]})
            if not checkpoints:
                censored.append({"source_task_id": task_id, "status": "censored",
                    "reason_counts": dict(reasons)})
        return tasks, censored
    raise ValueError(f"no adapter for family {args.family}")


def _check_collection_window(args) -> None:
    window = getattr(args, "collection_window", "full")
    if (window not in controls.COLLECTION_WINDOWS or (window != "full"
            and (args.family not in ("arrivals", "withdrawals")
                 or (args.family == "withdrawals" and args.treatment not in ("support-cycle", "sweep"))
                 or (args.family == "arrivals" and getattr(args, "fork_eligibility", "all") != "focal-incorrect")))):
        raise ValueError("Figure 2 windows require focal-incorrect arrivals or support-cycle/sweep withdrawals")


def _check_task_id_selection(args) -> None:
    if getattr(args, "task_ids_file", None) is not None:
        if (args.shard_index, args.shard_count) != (0, 1):
            raise ValueError("exact task IDs selection requires the unsharded registered schedule")


def preflight(args) -> dict[str, Any]:
    _check_task_id_selection(args)
    fork_eligibility = getattr(args, "fork_eligibility", "all")
    if (fork_eligibility not in controls.FORK_ELIGIBILITY
            or (args.family != "arrivals" and fork_eligibility != "all")):
        raise ValueError("non-default fork eligibility is valid only for registered arrivals")
    _check_collection_window(args)
    v8.check_prompt_contract()
    checkpoint = checkpoint_provenance(args.checkpoint)
    manifest, parents = input_manifest(args)
    if args.family == "scripted-parents":
        # The only exact count is the approved family schedule itself; task
        # eligibility/censoring of descendant forks is always parent-derived.
        tasks, censored = derive_tasks(args, parents)
    else:
        tasks, censored = derive_tasks(args, parents)
    schedule_task_count = len(tasks)
    if args.family == "fixed-shadow":
        expected = {(support, replicate) for support in v8.SUPPORTS for replicate in range(1, 11)}
        observed = {(row["meta"]["support"], row["meta"]["replicate"]) for row in parents.values()}
        if observed != expected or len(parents) != len(expected):
            raise ValueError("fixed-shadow requires all forty registered V8 baseline parents")
        if len(tasks) != 360 or any(sum(t["source_task_id"] == parent_id for t in tasks) != 9 for parent_id in parents):
            raise ValueError("fixed-shadow must fork each of forty parents for its nine uninformed focals")
        tasks = controls.select_task_shard(tasks, shard_index=args.shard_index,
                                           shard_count=args.shard_count)
        if len(tasks) != len(range(args.shard_index, schedule_task_count, args.shard_count)):
            raise ValueError("fixed-shadow shard selection differs from its registered ordinal rule")
    if args.family in ("belief-probes", "rationale-probes"):
        expected = {(support, replicate) for support in v8.SUPPORTS for replicate in range(1, 11)}
        observed = {(row["meta"]["support"], row["meta"]["replicate"]) for row in parents.values()}
        if observed != expected or len(parents) != len(expected):
            raise ValueError("belief probes require all forty registered V8 baseline histories")
    if args.family == "arrivals":
        expected = {(support, replicate) for support in v8.SUPPORTS for replicate in range(1, 51)}
        observed = {(row["meta"]["support"], row["meta"]["replicate"]) for row in parents.values()}
        if observed != expected or len(parents) != len(expected):
            raise ValueError("arrival branches require the two hundred V8 scripted-parent games")
    if args.family == "withdrawals" and args.treatment == "support-cycle":
        expected = {(support, replicate) for support in v8.SUPPORTS for replicate in range(1, 51)}
        observed = {(row["meta"]["support"], row["meta"]["replicate"]) for row in parents.values()}
        if observed != expected or len(parents) != len(expected):
            raise ValueError("support-cycle parents must be the complete V8 scripted-parent schedule")
    task_id_selection = None
    if getattr(args, "task_ids_file", None) is not None:
        task_id_selection = controls.read_task_ids_file(args.task_ids_file)
        tasks = controls.select_task_ids(tasks, task_id_selection)
    expected_design = controls.protocol_design(args.family, treatment=args.treatment,
        probe_version=getattr(args, "probe_version", "v1"))
    defn = {"experiment_id": EXPERIMENT_ID, "campaign_family": v8.CAMPAIGN_FAMILY,
        "prompt_version": "v8", "objective": "individual", "kind": args.family,
        "protocol_design": expected_design, "treatment": args.treatment,
        "source_manifest": manifest, "tasks": tasks, "censored_candidates": censored,
        "schedule_task_count": schedule_task_count,
        "shard": {"index": args.shard_index, "count": args.shard_count,
                  "assignment": "registered task ordinal modulo shard count"},
        "serving": serving_metadata(parallel_games=20 if args.family in ("scripted-parents", "arrivals", "withdrawals") else 1),
        "selection": "all task counts are registry-derived or dynamically derived from hash-pinned V8 parents",
        "checkpoint": checkpoint, "base_url": args.base_url}
    if task_id_selection is not None:
        defn["task_id_selection"] = task_id_selection
    selection_audit = None
    if args.family == "arrivals" and fork_eligibility != "all":
        selection_audit = controls.arrival_selection_audit(tasks, censored,
            treatment={"single": "one", "consecutive": "staggered"}.get(args.treatment, args.treatment),
            fork_eligibility=fork_eligibility)
        # Keep the legacy all-forks definition byte-identical: optional keys are
        # present only for the explicitly selected focal-incorrect risk set.
        defn["fork_eligibility"] = fork_eligibility
        defn["selection_audit"] = selection_audit
    if getattr(args, "collection_window", "full") == "figure2":
        defn["collection_window"] = "figure2"
    result = {"definition": defn, "definition_sha256": controls.fingerprint(defn),
        "task_count": len(tasks), "censored_count": len(censored),
        "schedule_task_count": schedule_task_count,
        "shard": {"index": args.shard_index, "count": args.shard_count,
                  "task_ids": [task["task_id"] for task in tasks]},
        "parent_count": len(parents), "expected_supports": sorted(expected_support_schedule(args.family, args.treatment)),
        "generated_calls": planned_generated_calls(args.family, args.treatment, tasks)}
    if selection_audit is not None:
        result.update(candidate_task_count=selection_audit["candidate_count"],
            selection_sha256=selection_audit["selection_sha256"],
            right_censored_followup_count=selection_audit["right_censored_followup_count"])
    if args.family == "rationale-probes":
        from consensus_dynamics import pnas_v8_rationale as rationale
        rationale.check_contract()
        defn["experiment_id"] = rationale.EXPERIMENT_ID
        defn["rationale_contract"] = rationale.contract()
        defn["rationale_contract_sha256"] = rationale.fingerprint(rationale.contract())
        # Full-cohort assignments stay frozen even for a selective recovery.
        all_tasks = rationale.derive_tasks(parents, args.treatment)
        defn["counterbalance"] = rationale.assignment_manifest(all_tasks)
        result["definition_sha256"] = controls.fingerprint(defn)
        result["counterbalance"] = defn["counterbalance"]
    if args.family in ("belief-probes", "rationale-probes"):
        result["histories"] = len({(task["parent_task_id"], task["agent"], task["decision_round"])
                                  for task in tasks})
        result["source_games"] = len({task["parent_task_id"] for task in tasks})
    return result


def v8_request(votes: list[int], *, agent: int, round_number: int, design: str,
               shadow: dict[str, Any] | None = None) -> dict[str, Any]:
    if shadow is None or agent == shadow["focal_agent"] or agent == shadow["source_index"]:
        agree, disagree = controls.counts(votes, agent)
    else:
        own = votes[agent]
        agree = sum((shadow["shadow_opinion"] if i == shadow["focal_agent"] else vote) == own
                    for i, vote in enumerate(votes) if i != agent)
        disagree = 9 - agree
    prompt = (assigned_initial_prompt if round_number == 1 else observation_prompt)(agree, disagree, population_size=10, prompt_version="v8")
    instruction = role_instructions(False, instruction_variant="individual_goal", prompt_version="v8",
        protocol_variant=design, population_size=10)
    return {"agent": agent, "is_source": False, "decision_type": "llm",
        "agree_count": agree, "disagree_count": disagree,
        "true_agree_count": controls.counts(votes, agent)[0] if shadow is not None else agree,
        "true_disagree_count": controls.counts(votes, agent)[1] if shadow is not None else disagree,
        "instructions": instruction, "prompt": prompt,
        "request_seed": request_seed_for_round(sampling_seed=0, agent_index=agent, round_number=round_number)}


def _client_request(client, request: dict[str, Any], *, previous_id: str | None, round_number: int,
                    seed: int) -> dict[str, Any]:
    response = client.create_action(instructions=request["instructions"], prompt=request["prompt"],
                                    previous_response_id=previous_id, round_number=round_number)
    call = {**request, "request_seed": request_seed_for_round(sampling_seed=seed,
        agent_index=request["agent"], round_number=round_number),
        "action": response.action, "response_id": response.response_id,
        "usage": asdict(response.usage), "reasoning_summaries": list(response.reasoning_summaries)}
    if call["action"] not in ("stay", "switch"):
        raise ExperimentError("action response is outside STAY/SWITCH")
    return call


def _source_call(agent: int, votes: list[int], *, source: int) -> dict[str, Any]:
    agree, disagree = controls.counts(votes, agent)
    return {"agent": agent, "is_source": agent == source,
        "decision_type": "fixed_source_policy", "policy": "fixed_correct_source",
        "agree_count": agree, "disagree_count": disagree, "action": "stay"}


def run_scripted_parent(args, task: dict[str, Any], path: Path, definition: dict[str, Any], *, job_id: str) -> dict[str, Any]:
    assignment = build_fixed_majority_design(task["seed"], assignment_namespace=controls.PARENT_ASSIGNMENT_NAMESPACE,
        initial_correct_support=task["support"], focal_initially_correct=False)
    design = v8.PARENT_DESIGN
    instructions = role_instructions(False, instruction_variant="individual_goal", prompt_version="v8",
                                     protocol_variant=design)
    rules = rules_for_instruction_variant("individual_goal", prompt_version="v8")
    prompts = {"initial": assigned_initial_prompt(0, 9, population_size=10, prompt_version="v8"),
               "later": observation_prompt(0, 9, population_size=10, prompt_version="v8")}
    config = {"model": SPEC.served_model, "prompt_version": "v8", "instruction_variant": "individual_goal",
        "num_agents": 10, "population_size": 10, "num_rounds": v8.NUM_ROUNDS, "decision_rounds": v8.NUM_ROUNDS - 1, "state_count": v8.NUM_ROUNDS, "post_consensus_rounds": None,
        "initialization": "exact_correct_support", "initial_correct_support": task["support"],
        "protocol_variant": design, "focal_agent": assignment.focal_index,
        "majority_follower_indices": list(assignment.majority_follower_indices),
        "source_action_policy": "fixed_correct_source_stay",
        "prompt_sha256": v8.fingerprint(rules),
        "decision_prompt_sha256": {key: v8.fingerprint(value) for key, value in prompts.items()},
        "custom_initializer": "gemma4_scripted_explorer_v1"}
    result = {"artifact_schema": "pnas_v8_scripted_parent_game_v1", "experiment_id": v8.PARENT_DESIGN,
        "protocol": v8.protocol_id(family=design), "status": "in_progress", "task": task,
        "task_id": task["task_id"], "seed": task["seed"], "source_index": assignment.source_index,
        "correct_bit": assignment.correct_bit, "config": config,
        "contract_sha256": v8.fingerprint({"protocol": v8.protocol_id(family=design), "rules": rules,
            "instructions": instructions}), "definition_sha256": controls.fingerprint(definition),
        "serving": definition["serving"], "job_id": job_id,
        "code_commit": _commit(), "rounds": [{"round": 0, "origin": "assigned_initial_state",
            "votes": list(assignment.initial_votes), "correct_support": task["support"], "calls": []}]}
    client = client_for(args.base_url, seed=task["seed"], agent=assignment.focal_index)
    previous_id = None
    controls.atomic_json(path, result)
    for r in range(1, v8.NUM_ROUNDS):
        prior = result["rounds"][-1]["votes"]
        prepared = prepare_round(prior, assignment)
        agree, disagree = controls.counts(prior, assignment.focal_index)
        request = v8_request(prior, agent=assignment.focal_index, round_number=r, design=design)
        request.update(agree_count=agree, disagree_count=disagree)
        result["pending_round"] = {"round": r, "request": request}
        controls.atomic_json(path, result)
        call = _client_request(client, request, previous_id=previous_id, round_number=r, seed=task["seed"])
        previous_id = call["response_id"]
        other_calls = [dict(c) for c in prepared.scripted_calls]
        row = controls.round_from_calls(prior, source_index=assignment.source_index,
            correct_bit=assignment.correct_bit, round_number=r, focal_call=call,
            scripted_calls=other_calls, origin="synchronous_action")
        result["rounds"].append(row)
        result.pop("pending_round")
        controls.atomic_json(path, result)
    result.update(status="complete", summary={"generated_llm_calls": (v8.NUM_ROUNDS - 1),
        "total_usage": {k: sum(c["usage"][k] for row in result["rounds"][1:] for c in row["calls"]
                               if c["agent"] == assignment.focal_index) for k in controls.USAGE_FIELDS},
        "termination_reason": "two_followup_decisions" if result.get("task", {}).get("final_round") else "max_rounds"})
    validate_scripted_parent(result, task, assignment)
    controls.atomic_json(path, result)
    return result


def validate_scripted_parent(game: dict[str, Any], task: dict[str, Any], assignment=None) -> dict[str, Any]:
    if assignment is None:
        assignment = build_fixed_majority_design(task["seed"], assignment_namespace=controls.PARENT_ASSIGNMENT_NAMESPACE,
            initial_correct_support=task["support"], focal_initially_correct=False)
    controls.validate_v8_game(game, {**task, "model": MODEL_KEY}, expected_design=v8.PARENT_DESIGN)
    controls.validate_scripted_parent(game, {**task, "model": MODEL_KEY})
    if game.get("task") != task:
        raise ValueError("V8 scripted parent task record differs")
    return game


def _commit() -> str:
    import subprocess
    try:
        value = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        value = "0" * 40
    return value if re.fullmatch(r"[0-9a-f]{40}", value) else "0" * 40


def artifact_path(root: Path, task: Mapping[str, Any]) -> Path:
    flat = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(task["task_id"])).strip("_")
    return root / (flat + ".json")


def write_campaign_definition(args, plan: dict[str, Any]) -> Path:
    path = args.output_root / "definition.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old != plan["definition"]:
            raise ValueError("existing output definition differs; use a fresh family root")
    else:
        controls.atomic_json(path, plan["definition"])
    return path


def run_campaign(args, plan: dict[str, Any], parents: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    from consensus_dynamics.gemma_scripted_explorer_engine import validate_focal_call

    if getattr(args,"task_ids_file",None) is not None:
        from scripts.experiments.pipelines.pnas_v8_policy import require_recovery_selection
        require_recovery_selection(os.environ.get("AMOS_PNAS_V8_RECOVERY_RECEIPT"),ledger_path=os.environ.get("AMOS_PNAS_V8_WAVE_LEDGER"),campaign_root=args.output_root,selected_ids=[task["task_id"] for task in plan["definition"]["tasks"]],logical_campaign=f"{args.family}/{MODEL_KEY}/{args.treatment or 'baseline'}")
    healthy, detail = check_vllm_server_health(args.base_url)
    if not healthy:
        raise ValueError(f"loopback vLLM health check failed: {detail}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        definition_path = write_campaign_definition(args, plan)
        job_path = args.output_root / "jobs" / f"{args.job_id}.json"
        if job_path.exists():
            raise ValueError("job ID already has a campaign journal")
        manifest = {"job_id": args.job_id, "family": args.family, "treatment": args.treatment,
            "definition_path": str(definition_path.resolve()),
            "definition_sha256": controls.file_sha256(definition_path), "shard": plan["definition"]["shard"],
            "status": "running",
            "started_at": utc_now(), "outcomes": [], "failed_tasks": [], "unattempted_tasks": []}
        stop = {"requested": False}
        def handle_signal(signum, frame):
            stop["requested"] = True
        old_handlers = {sig: signal.signal(sig, handle_signal) for sig in (signal.SIGTERM, signal.SIGUSR1)}
        controls.atomic_json(job_path, manifest)
        try:
            task_rows = iter(plan["definition"]["tasks"])
            parallel = 20 if args.family in ("scripted-parents", "arrivals", "withdrawals") else 1
            # Keep only a bounded set in flight so a confirmed outage/campaign
            # error prevents any later task from being scheduled.
            exhausted = False
            with ThreadPoolExecutor(max_workers=parallel) as executor:
                futures = {}
                while futures or (not exhausted and not stop["requested"]):
                    while len(futures) < parallel and not exhausted and not stop["requested"]:
                        try:
                            task = next(task_rows)
                        except StopIteration:
                            exhausted = True
                            break
                        target = artifact_path(args.output_root, task)
                        journal = target.with_name(target.stem + ".attempt.json")
                        if target.exists() or journal.exists():
                            manifest["failed_tasks"].append({"task_id": task["task_id"],
                                "reason": "existing attempt requires explicit recovery"})
                            continue
                        controls.atomic_json(journal, {"task_id": task["task_id"], "job_id": args.job_id,
                            "status": "in_progress", "started_at": utc_now(),
                            "definition_sha256": plan["definition_sha256"]})
                        if args.family == "scripted-parents":
                            future = executor.submit(run_scripted_parent, args, task, target,
                                plan["definition"], job_id=args.job_id)
                        elif args.family == "fixed-shadow":
                            future = executor.submit(run_fixed_shadow, args, task, target,
                                plan["definition"], parents[task["source_task_id"]], job_id=args.job_id)
                        elif args.family == "arrivals":
                            future = executor.submit(run_arrival, args, task, target,
                                plan["definition"], parents[task["parent_task_id"]], job_id=args.job_id)
                        elif args.family == "rationale-probes":
                            future = executor.submit(run_rationale, args, task, target,
                                plan["definition"], parents[task["parent_task_id"]], job_id=args.job_id)
                        elif args.family == "belief-probes":
                            future = executor.submit(run_probe, args, task, target,
                                plan["definition"], parents[task["parent_task_id"]], job_id=args.job_id)
                        else:
                            future = executor.submit(run_withdrawal, args, task, target,
                                plan["definition"], parents[task.get("source_task_id", task.get("parent_task_id"))],
                                job_id=args.job_id)
                        futures[future] = (task, target, journal)
                    if not futures:
                        break
                    done, _ = wait(tuple(futures), return_when=FIRST_COMPLETED)
                    for future in done:
                        task, target, journal = futures.pop(future)
                        try:
                            future.result()
                        except Exception as exc:
                            manifest["failed_tasks"].append({"task_id": task["task_id"],
                                "artifact": str(target), "error_type": type(exc).__name__, "error": str(exc)})
                            if isinstance(exc, ExperimentError):
                                healthy, detail = check_vllm_server_health(args.base_url)
                                if not healthy:
                                    manifest["status"] = "server_outage"
                                    stop["requested"] = True
                                    manifest["server_health"] = detail
                            else:
                                manifest["status"] = "campaign_error"
                                stop["requested"] = True
                        else:
                            manifest["outcomes"].append({"task_id": task["task_id"], "status": "complete",
                                "artifact": str(target), "sha256": controls.file_sha256(target)})
                            journal.unlink(missing_ok=True)
                        controls.atomic_json(job_path, manifest)
            if not exhausted:
                manifest["unattempted_tasks"].extend(task["task_id"] for task in task_rows)
        finally:
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)
        if manifest["status"] == "running":
            manifest["status"] = "complete" if not manifest["failed_tasks"] and not manifest["unattempted_tasks"] else "incomplete"
        manifest["finished_at"] = utc_now()
        controls.atomic_json(job_path, manifest)
        if manifest["status"] not in ("complete", "incomplete"):
            raise ExperimentError(f"V8 controls stopped: {manifest['status']}")
        if args.family in ("scripted-parents", "arrivals"):
            write_parent_manifest(args, plan, manifest)
        return manifest


def write_parent_manifest(args, plan: dict[str, Any], job: dict[str, Any]) -> Path:
    """Publish completed V8 game inputs for downstream controls, retaining gaps."""
    inputs = []
    for outcome in job["outcomes"]:
        path = Path(outcome["artifact"]).resolve()
        if not path.is_file() or controls.file_sha256(path) != outcome["sha256"]:
            raise ValueError("completed control artifact changed before manifest publication")
        game = json.loads(path.read_text())
        task = game.get("task", {})
        inputs.append({"task_id": game["task_id"], "path": str(path), "sha256": outcome["sha256"],
            "model": MODEL_KEY, "support": task["support"], "replicate": task["replicate"],
            "seed": task["seed"], "protocol_design": game["config"]["protocol_variant"]})
    inputs.sort(key=lambda row: row["task_id"])
    value = {"campaign_family": v8.CAMPAIGN_FAMILY, "prompt_version": "v8", "objective": "individual",
        "kind": ("arrival-windows" if args.family == "arrivals"
            and getattr(args, "collection_window", "full") == "figure2" else args.family),
        "protocol_design": plan["definition"]["protocol_design"],
        "treatment": args.treatment, "source_definition_path": str((args.output_root / "definition.json").resolve()),
        "source_definition_sha256": controls.file_sha256(args.output_root / "definition.json"),
        "job_id": job["job_id"], "status": job["status"], "inputs": inputs,
        "censored_or_unattempted": {"censored_candidates": plan["definition"]["censored_candidates"],
            "failed_tasks": job["failed_tasks"], "unattempted_tasks": job["unattempted_tasks"]}}
    path = args.output_root / "parent-manifest.json"
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError("existing V8 parent manifest differs; preserve it and use a fresh campaign root")
    if not path.exists():
        controls.atomic_json(path, value)
    return path


def run_fixed_shadow(args, task: dict[str, Any], path: Path, definition: dict[str, Any], parent: dict[str, Any], *, job_id: str):
    game = parent["game"]
    source, correct, focal, shadow = game["source_index"], game["correct_bit"], task["focal_agent"], task["shadow_opinion"]
    design = v8.SHADOW_DESIGN
    initial = list(game["rounds"][0]["votes"])
    if initial[focal] != shadow:
        raise ValueError("shadow must freeze the focal's assigned R0 opinion")
    clients = {a: client_for(args.base_url, seed=task["seed"], agent=a) for a in range(10) if a != source}
    previous = {a: None for a in clients}
    result = _new_result(task, path, definition, parent, design, game, job_id,
        rounds=[json.loads(json.dumps(game["rounds"][0]))])
    result["config"].update({"shadow_opinion": shadow, "focal_agent": focal})
    controls.atomic_json(path, result)
    for r in range(1, v8.NUM_ROUNDS):
        prior = result["rounds"][-1]["votes"]
        requests = {a: v8_request(prior, agent=a, round_number=r, design=design,
            shadow={"focal_agent": focal, "source_index": source, "shadow_opinion": shadow})
            for a in clients}
        calls = [_source_call(source, prior, source=source)]
        with ThreadPoolExecutor(max_workers=9) as pool:
            pending = {pool.submit(_client_request, clients[a], requests[a], previous_id=previous[a],
                                   round_number=r, seed=task["seed"]): a for a in clients}
            for future in as_completed(pending):
                a = pending[future]
                call = future.result()
                previous[a] = call["response_id"]
                calls.append(call)
        call_focal = next(c for c in calls if c["agent"] == focal)
        others = [c for c in calls if c["agent"] != focal]
        result["rounds"].append(controls.round_from_calls(prior, source_index=source,
            correct_bit=correct, round_number=r, focal_call=call_focal,
            scripted_calls=others, origin="fixed_shadow_action"))
        controls.atomic_json(path, result)
    _complete_game(result)
    validate_shadow(result, task, definition, parent)
    controls.atomic_json(path, result)
    return result


def validate_shadow(game: dict[str, Any], task: dict[str, Any], definition: dict[str, Any], parent: dict[str, Any]):
    controls._validate_custom_llm_calls(game)
    controls.validate_v8_game(game, {"model": MODEL_KEY, "support": task["support"],
        "replicate": task["replicate"], "seed": task["seed"]}, expected_design=v8.SHADOW_DESIGN)
    if (game.get("artifact_schema") != "pnas_v8_fixed_shadow_game_v1"
            or game.get("experiment_id") != EXPERIMENT_ID
            or game.get("parent", {}).get("sha256") != parent["sha256"]
            or game.get("parent", {}).get("task_id") != parent["task_id"]
            or game.get("parent", {}).get("path") != parent["path"]
            or game.get("parent", {}).get("protocol") != parent["game"]["protocol"]
            or game.get("task", {}).get("source_task_id") != parent["task_id"]
            or task.get("source_sha256") != parent["sha256"]
            or game["rounds"][0] != parent["game"]["rounds"][0]
            or game.get("config", {}).get("focal_agent") != task["focal_agent"]
            or game.get("config", {}).get("shadow_opinion") != task["shadow_opinion"]):
        raise ValueError("fixed-shadow source or focal identity mismatch")
    for r in range(1, v8.NUM_ROUNDS):
        prior = game["rounds"][r-1]["votes"]
        for call in game["rounds"][r]["calls"]:
            if call["agent"] == game["source_index"]:
                continue
            request = v8_request(prior, agent=call["agent"], round_number=r,
                design=v8.SHADOW_DESIGN, shadow={"focal_agent": task["focal_agent"],
                    "source_index": game["source_index"], "shadow_opinion": task["shadow_opinion"]})
            for key in ("agree_count", "disagree_count", "true_agree_count", "true_disagree_count", "instructions", "prompt"):
                if call.get(key) != request[key]:
                    raise ValueError("fixed-shadow feedback request differs")
    return game


def run_arrival(args, task: dict[str, Any], path: Path, definition: dict[str, Any], parent: dict[str, Any], *, job_id: str):
    design = controls.protocol_design("arrivals", treatment=task["treatment"])
    fork = task["fork_round"]
    explorers = task["explorer_agents"]
    departures = ({explorers[0]: fork} if task["treatment"] == "one" else
        {a: fork for a in explorers} if task["treatment"] == "simultaneous" else
        {explorers[0]: fork, explorers[1]: fork + 1})
    window = getattr(args, "collection_window", "full") == "figure2"
    result = _play_scripted_fork(args, task, path, definition, parent, design, job_id=job_id,
        departures=departures, fork_round=fork, final_round=task.get("collect_through_round", (v8.NUM_ROUNDS - 1)),
        observation_window=window)
    if window:
        controls.validate_arrival_observation_window(result, {**task, "model": MODEL_KEY})
    else:
        controls.validate_arrival_branch(result, {**task, "model": MODEL_KEY})
    return result


def _new_result(task, path, definition, parent, design, source_game, job_id, *, rounds):
    focal = task.get("focal_agent", source_game["config"].get("focal_agent"))
    result = {"artifact_schema": "pnas_v8_fixed_shadow_game_v1" if design == v8.SHADOW_DESIGN else "pnas_v8_control_game_v1",
        "experiment_id": EXPERIMENT_ID, "protocol": v8.protocol_id(family=design), "status": "in_progress",
        "task": task, "task_id": task["task_id"], "seed": task["seed"], "source_index": source_game["source_index"],
        "correct_bit": source_game["correct_bit"], "config": {"model": SPEC.served_model, "prompt_version": "v8",
            "instruction_variant": "individual_goal", "num_agents": 10, "num_rounds": v8.NUM_ROUNDS, "decision_rounds": v8.NUM_ROUNDS - 1, "state_count": v8.NUM_ROUNDS,
            "post_consensus_rounds": None, "initialization": "exact_correct_support",
            "initial_correct_support": task["support"], "protocol_variant": design,
            "source_action_policy": "fixed_correct_source_stay",
            "prompt_sha256": v8.fingerprint(rules_for_instruction_variant("individual_goal", prompt_version="v8")),
            "decision_prompt_sha256": {
                "initial": v8.fingerprint(assigned_initial_prompt(0, 9, prompt_version="v8")),
                "later": v8.fingerprint(observation_prompt(0, 9, prompt_version="v8"))},
            "focal_agent": focal}, "contract_sha256": v8.fingerprint({"experiment_id": EXPERIMENT_ID,
            "protocol": v8.protocol_id(family=design), "task": task}),
        "definition_sha256": controls.fingerprint(definition), "serving": definition["serving"],
        "job_id": job_id, "code_commit": _commit(), "parent": controls.parent_reference(parent,
            fork_round=task.get("fork_round"), focal_agent=focal), "rounds": rounds}
    followers = source_game.get("config", {}).get("majority_follower_indices")
    if followers is not None:
        result["config"]["majority_follower_indices"] = list(followers)
    return result


def _complete_game(result: dict[str, Any]):
    focal = result["config"].get("focal_agent")
    cut = int(result.get("inherited_through_round", 0))
    llm_calls = [c for row in result["rounds"][1:] for c in row["calls"] if c.get("decision_type") == "llm"]
    shared_rounds = set(result.get("shared_response_rounds", ()))
    generated = [c for r, row in enumerate(result["rounds"][1:], start=1) for c in row["calls"]
                 if c.get("decision_type") == "llm" and r > cut and r not in shared_rounds]
    inherited = [c for r, row in enumerate(result["rounds"][1:], start=1) for c in row["calls"]
                 if c.get("decision_type") == "llm" and (r <= cut or r in shared_rounds)]
    if result.get("artifact_schema") == "pnas_v8_fixed_shadow_game_v1":
        generated = llm_calls
        inherited = []
    result.update(status="complete", summary={"generated_llm_calls": len(generated),
        "inherited_llm_calls": len(inherited),
        "shared_inherited_llm_calls": len(shared_rounds),
        "total_usage": {key: sum(c.get("usage", {}).get(key, 0) for c in generated)
                        for key in controls.USAGE_FIELDS},
        "inherited_usage": {key: sum(c.get("usage", {}).get(key, 0) for c in inherited)
                            for key in controls.USAGE_FIELDS},
        "termination_reason": "max_rounds"})


def _play_scripted_fork(args, task: dict[str, Any], path: Path, definition: dict[str, Any], parent: dict[str, Any],
                        design: str, *, job_id: str, arrivals: Mapping[int, int] | None = None,
                        departures: Mapping[int, int] | None = None, withdrawals: Mapping[int, int] | None = None,
                        fork_round: int | None = None, final_round: int = (v8.NUM_ROUNDS - 1),
                        persistent_agents: list[int] | tuple[int, ...] | None = None,
                        shared_calls: Mapping[int, Mapping[str, Any]] | None = None,
                        shared_response_parent: Mapping[str, Any] | None = None,
                        initial_parent: dict[str, Any] | None = None,
                        observation_window: bool = False):
    """Play a V8 focal continuation with scripted synchronous actors.

    The saved focal action at `fork_round` remains in the inherited prefix.  A
    fresh conversation is restored from every actual V8 focal action and trace
    before the first altered observation is requested.
    """
    source_game = (initial_parent or parent)["game"]
    parent_game = parent["game"]
    focal = int(parent_game["config"].get("focal_agent", parent_game["config"].get("focal_index")))
    source, correct = parent_game["source_index"], parent_game["correct_bit"]
    followers = parent_game["config"].get("majority_follower_indices", [])
    if fork_round is None:
        fork_round = int(task.get("fork_round", 0))
    if not followers:
        # Ordinary baseline parents need no fixed-majority roster. The script
        # role roster is pinned by this control task's explicit participant list.
        followers = task.get("majority_follower_indices", [])
    if len(followers) != 8:
        raise ValueError("scripted continuation requires the pinned eight-follower roster")
    intervention_round = int(fork_round)
    if not 1 <= intervention_round <= (v8.NUM_ROUNDS - 1):
        raise ValueError("intervention must occur in a decision round")
    prefix_round = int(task.get("inherit_through_round", intervention_round - 1))
    if prefix_round != intervention_round - 1:
        raise ValueError("custom branch must preserve the complete source prefix before its first intervention")
    rounds = json.loads(json.dumps(source_game["rounds"][:prefix_round + 1]))
    result = _new_result(task, path, definition, parent, design, parent_game, job_id, rounds=rounds)
    result["artifact_schema"] = "pnas_v8_arrival_game_v1" if arrivals or departures else "pnas_v8_withdrawal_game_v1"
    if observation_window:
        result["artifact_schema"] = ("pnas_v8_support_cycle_observation_window_v1" if arrivals
            and task.get("treatment") == "support-cycle" else
            "pnas_v8_arrival_observation_window_v1" if arrivals or departures
            else "pnas_v8_withdrawal_observation_window_v1")
    result["config"].update({"focal_agent": focal, "majority_follower_indices": list(followers),
        "intervention": {"arrivals": dict(arrivals or {}), "departures": dict(departures or {}),
                         "withdrawals": dict(withdrawals or {})}})
    prior = result["rounds"][-1]["votes"]
    inherited_focal = next(c for c in source_game["rounds"][intervention_round]["calls"]
                           if c["agent"] == focal)
    scripted, script_calls = controls.scripted_actions(prior, source_index=source, correct_bit=correct,
        focal_index=focal, round_number=intervention_round, majority_followers=followers,
        departure_rounds=departures, arrival_rounds=arrivals, withdrawal_rounds=withdrawals,
        persistent=set(persistent_agents or ()) | set((arrivals or {}).keys()) | set((departures or {}).keys()))
    if not scripted and len(script_calls) != 9:
        raise ValueError("intervention did not create the nine scripted participant actions")
    result["rounds"].append(controls.round_from_calls(prior, source_index=source, correct_bit=correct,
        round_number=intervention_round, focal_call=inherited_focal, scripted_calls=script_calls,
        origin="scripted_arrival" if arrivals or departures else "scripted_support_withdrawal"))
    result["inherited_through_round"] = intervention_round
    result["shared_response_rounds"] = []
    result["shared_response_parent"] = dict(shared_response_parent) if shared_response_parent else None
    history = history_for_agent(result["rounds"], focal)
    client = client_for(args.base_url, seed=task["seed"], agent=focal)
    previous_id = client.restore_history(history) if history else None
    controls.atomic_json(path, result)
    for r in range(intervention_round + 1, final_round + 1):
        if (observation_window and departures
                and r > controls.figure2_arrival_end(result, task)):
            break
        if (observation_window and arrivals
                and r > controls.figure2_support_cycle_end(result, task)):
            break
        prior = result["rounds"][-1]["votes"]
        request = v8_request(prior, agent=focal, round_number=r, design=design)
        if shared_calls and r in shared_calls:
            call = json.loads(json.dumps(shared_calls[r]))
            if any(call.get(key) != request[key] for key in
                   ("agree_count", "disagree_count", "instructions", "prompt")):
                raise ValueError("inherited shared focal response was generated from another observation")
            result["shared_response_rounds"].append(r)
        else:
            call = _client_request(client, request, previous_id=previous_id, round_number=r, seed=task["seed"])
            previous_id = call["response_id"]
        scripted, calls = controls.scripted_actions(prior, source_index=source, correct_bit=correct,
            focal_index=focal, round_number=r, majority_followers=followers,
            departure_rounds=departures, arrival_rounds=arrivals, withdrawal_rounds=withdrawals,
            persistent=set(persistent_agents or ()) | set((arrivals or {}).keys()) | set((departures or {}).keys()))
        event_rounds = set((arrivals or {}).values()) | set((departures or {}).values())
        event_rounds |= set((withdrawals or {}).values())
        origin = ("scripted_support_withdrawal" if withdrawals and r in withdrawals.values()
                  else "scripted_arrival" if (arrivals or departures) and r in event_rounds
                  else "synchronous_action")
        row = controls.round_from_calls(prior, source_index=source, correct_bit=correct,
            round_number=r, focal_call=call, scripted_calls=calls, origin=origin)
        result["rounds"].append(row)
        if shared_calls and r in shared_calls:
            previous_id = client.restore_history(history_for_agent(result["rounds"], focal))
        controls.atomic_json(path, result)
    _complete_game(result)
    if observation_window:
        result["status"] = "window_complete"
        result["collection_end_round"] = result["rounds"][-1]["round"]
        result["summary"]["termination_reason"] = "figure2_observation_window"
    controls.validate_v8_game(result, {"model": MODEL_KEY, "support": task["support"],
        "replicate": task["replicate"], "seed": task["seed"]}, expected_design=design,
        expected_rounds=len(result["rounds"]))
    controls.atomic_json(path, result)
    return result


def run_withdrawal(args, task, path, definition, parent, *, job_id: str):
    if args.treatment == "support-cycle":
        return _run_support_cycle(args, task, path, definition, parent, job_id=job_id)
    return _run_two_followup(args, task, path, definition, parent, job_id=job_id)


def _run_support_cycle(args, task, path, definition, parent, *, job_id: str):
    source = parent["game"]
    event = next((row for row in controls.first_entry_candidates({task["parent_task_id"]: parent})
                  if row["parent_task_id"] == task["parent_task_id"]), None)
    if event is None or event["entry_round"] != task["entry_round"] or event["companions"] != task["companions"]:
        raise ValueError("support-cycle parent no longer meets its hash-derived entry selection")
    e, companions = event["entry_round"], tuple(event["companions"])
    arrivals = {companions[0]: e + 1,
                companions[1]: e + (1 if task["arrival_pattern"] == "together" else 2)}
    keep_task = {**task, "task_id": task["task_id"] + "/keep", "fork_round": e + 1,
                 "inherit_through_round": e, "focal_agent": event["focal_agent"],
                 "persistent_agents": list(companions), "arm": "keep", "final_round": (v8.NUM_ROUNDS - 1),
                 "model": MODEL_KEY, "treatment": args.treatment}
    window = getattr(args, "collection_window", "full") == "figure2"
    if window:
        keep_task["collection_window"] = "figure2"
    keep = _play_scripted_fork(args, keep_task, path, definition, parent,
        controls.protocol_design("withdrawals", treatment="support-cycle"), job_id=job_id,
        arrivals=arrivals, fork_round=e + 1, persistent_agents=companions, observation_window=window)
    (controls.validate_support_cycle_observation_window if window else controls.validate_support_cycle_keep)(
        keep, {**keep_task, "model": MODEL_KEY})
    keep_record = {"task_id": keep_task["task_id"],
        "meta": {"task_id": keep_task["task_id"], "model": MODEL_KEY,
        "support": task["support"], "replicate": task["replicate"], "seed": task["seed"]},
        "path": str(path.resolve()), "sha256": controls.file_sha256(path), "game": keep,
        "protocol_design": v8.WITHDRAWAL_DESIGNS[1]}
    cycle_parent = {"task_id": task["task_id"], "entry_round": e,
        "companions": list(companions), "focal_agent": event["focal_agent"]}
    checkpoints, rejection = controls.support_cycle_checkpoints(keep, cycle_parent,
        arrival_pattern=task["arrival_pattern"])
    child_records = []
    for checkpoint in checkpoints:
        q = checkpoint["checkpoint_round"]
        one_task = {**keep_task, "task_id": f"{task['task_id']}/q-{q:02d}/withdraw_one",
            "checkpoint_round": q, "fork_round": q, "inherit_through_round": q - 1,
            "checkpoint_parent_task_id": keep_task["task_id"],
            "final_round": q + 2 if getattr(args, "collection_window", "full") == "figure2" else (v8.NUM_ROUNDS - 1),
            "arm": "withdraw_one", "treatment": args.treatment}
        if getattr(args, "collection_window", "full") == "figure2":
            one_task["collection_window"] = "figure2"
        one_path = artifact_path(args.output_root, one_task)
        one = _run_withdrawal_branch(args, one_task, one_path, definition, keep_record,
            job_id=job_id, withdrawals={companions[0]: q}, persistent_agents=companions)
        both_task = {**one_task, "task_id": f"{task['task_id']}/q-{q:02d}/withdraw_both", "arm": "withdraw_both"}
        both_path = artifact_path(args.output_root, both_task)
        both = _run_withdrawal_branch(args, both_task, both_path, definition, keep_record,
            job_id=job_id, withdrawals={companions[0]: q, companions[1]: q}, persistent_agents=companions)
        consecutive_task = {**one_task, "task_id": f"{task['task_id']}/q-{q:02d}/withdraw_consecutive",
            "arm": "withdraw_consecutive"}
        consecutive_path = artifact_path(args.output_root, consecutive_task)
        first_call = next(c for c in one["rounds"][q + 1]["calls"] if c["agent"] == event["focal_agent"])
        shared_parent = _shared_response_reference(one_path, one, q=q, focal=event["focal_agent"])
        consecutive = _run_withdrawal_branch(args, consecutive_task, consecutive_path, definition, keep_record,
            job_id=job_id, withdrawals={companions[0]: q, companions[1]: q + 1},
            persistent_agents=companions, shared_calls={q + 1: first_call},
            shared_response_parent=shared_parent)
        child_records.extend(_child_refs((one_path, both_path, consecutive_path),
            (one, both, consecutive), q=q))
    index_path = path.with_suffix(".checkpoints.json")
    controls.atomic_json(index_path, {"experiment_id": EXPERIMENT_ID, "family": "support-cycle",
        "parent_task_id": task["parent_task_id"], "arrival_pattern": task["arrival_pattern"],
        "keep_control": {"path": str(path.resolve()), "sha256": controls.file_sha256(path)},
        "eligible_checkpoints": checkpoints, "censored_by_reason": dict(rejection),
        "withdrawal_children": child_records})
    return keep


def _run_two_followup(args, task, path, definition, parent, *, job_id: str):
    source_game = parent["game"]
    q, companions = task["checkpoint_round"], tuple(task["companions"])
    design = controls.protocol_design("withdrawals", treatment=args.treatment)
    requested_arms = task["arms"]
    final_round = (v8.NUM_ROUNDS - 1) if args.treatment == "withdraw-one" else q + 2
    values, value_paths, refs = {}, {}, []
    for arm in requested_arms:
        branch_task = {**task, "task_id": f"{task['task_id']}/{arm}", "arm": arm,
                       "fork_round": q, "inherit_through_round": q - 1,
                       "checkpoint_parent_task_id": parent["task_id"],
                       "treatment": args.treatment, "model": MODEL_KEY,
                       "final_round": final_round,
                       "matched_control_path": parent["path"],
                       "matched_control_sha256": parent["sha256"]}
        if getattr(args, "collection_window", "full") == "figure2":
            branch_task["collection_window"] = "figure2"
            branch_task["arrival_fork_round"] = task["fork_round"]
        departures = ({companions[0]: q} if arm == "withdraw_one" else
            {companions[0]: q, companions[1]: q} if arm == "withdraw_both" else
            {companions[0]: q, companions[1]: q + 1})
        branch_path = artifact_path(args.output_root, branch_task)
        shared = None
        if arm == "withdraw_consecutive":
            dependency = values.get("withdraw_one")
            if dependency is None:
                raise ValueError("consecutive withdrawal requires the same checkpoint's valid withdraw-one first response")
            shared_call = next(c for c in dependency["rounds"][q + 1]["calls"]
                               if c["agent"] == task["focal_agent"])
            shared = {q + 1: shared_call}
            shared_parent = _shared_response_reference(value_paths["withdraw_one"], dependency,
                q=q, focal=task["focal_agent"])
        else:
            shared_parent = None
        value = _run_withdrawal_branch(args, branch_task, branch_path, definition, parent,
            job_id=job_id, withdrawals=departures, persistent_agents=companions,
            shared_calls=shared, shared_response_parent=shared_parent)
        values[arm] = value
        value_paths[arm] = branch_path
        refs.extend(_child_refs((branch_path,), (value,), q=q))
    record = {"artifact_schema": "pnas_v8_withdrawal_checkpoint_v1", "experiment_id": EXPERIMENT_ID,
        "status": "complete", "task": task, "definition_sha256": controls.fingerprint(definition),
        "parent": controls.parent_reference(parent), "matched_control": {"path": parent["path"],
        "sha256": parent["sha256"]}, "arms": refs, "job_id": job_id, "code_commit": _commit()}
    controls.atomic_json(path, record)
    return record


def _run_withdrawal_branch(args, task, path, definition, parent, *, job_id, withdrawals,
                           persistent_agents, shared_calls=None, shared_response_parent=None):
    journal = path.with_name(path.stem + ".attempt.json")
    if path.exists() or journal.exists():
        raise ValueError("withdrawal arm already has an artifact/attempt journal")
    controls.atomic_json(journal, {"task_id": task["task_id"], "job_id": job_id,
        "status": "in_progress", "started_at": utc_now(), "definition_sha256": controls.fingerprint(definition)})
    try:
        result = _play_scripted_fork(args, task, path, definition, parent,
            controls.protocol_design("withdrawals", treatment=args.treatment),
            job_id=job_id, withdrawals=withdrawals, fork_round=task["checkpoint_round"],
            final_round=task["final_round"], persistent_agents=persistent_agents,
            shared_calls=shared_calls, shared_response_parent=shared_response_parent,
            observation_window=getattr(args, "collection_window", "full") == "figure2")
        result["matched_control"] = {"path": task.get("matched_control_path", parent["path"]),
            "sha256": task.get("matched_control_sha256", parent["sha256"])}
        window = getattr(args, "collection_window", "full") == "figure2"
        if not window and result["rounds"][-1]["round"] == task["final_round"]:
            result["summary"]["termination_reason"] = (
                "two_followup_decisions" if task.get("treatment") == "sweep" else
                "two_followup_decisions" if task["final_round"] < (v8.NUM_ROUNDS - 1) else "max_rounds")
        validator = controls.validate_withdrawal_observation_window if window else controls.validate_withdrawal_branch
        validator(result,
            {**task, "task_id": result["task_id"], "model": MODEL_KEY}, parent=parent)
        controls.atomic_json(path, result)
    except Exception:
        raise
    else:
        journal.unlink(missing_ok=True)
        return result


def _shared_response_reference(path: Path, game: dict[str, Any], *, q: int, focal: int) -> dict[str, Any]:
    call = next(c for c in game["rounds"][q + 1]["calls"] if c["agent"] == focal)
    return {"task_id": game["task_id"], "path": str(path.resolve()),
        "sha256": controls.file_sha256(path), "shared_round": q + 1,
        "response_id": call["response_id"],
        "focal_history_sha256": controls.fingerprint(history_for_agent(game["rounds"][:q + 2], focal))}


def _child_refs(paths, values, *, q):
    refs = []
    for path, value in zip(paths, values):
        refs.append({"task_id": value.get("task_id"), "arm": value.get("task", {}).get("arm"),
            "checkpoint_round": q, "path": str(path.resolve()), "sha256": controls.file_sha256(path),
            "status": value.get("status"), "summary": value.get("summary")})
    return refs


def run_rationale(args, task, path, definition, parent, *, job_id: str):
    """One journaled strict diagnostic request; never continue the saved game."""
    from consensus_dynamics import pnas_v8_rationale as rationale
    context = rationale.request_context(parent["game"], task)
    record = {"artifact_schema": "pnas_v8_rationale_probe_v1",
        "experiment_id": rationale.EXPERIMENT_ID, "protocol": context["protocol_id"],
        "status": "in_progress", "task": task, "definition_sha256": controls.fingerprint(definition),
        "contract_sha256": rationale.fingerprint(rationale.contract()),
        "parent": controls.parent_reference(parent), "request_context": context,
        "serving": definition["serving"], "job_id": job_id, "code_commit": _commit(),
        "pending_request": {"started_at": utc_now(), "request_seed": context["request_seed"]}}
    controls.atomic_json(path, record)
    client = client_for(args.base_url, seed=task["seed"], agent=task["agent"])
    previous_id = client.restore_history(context["messages"][:-1])
    try:
        response = _create_confidence(client, context, previous_id,
            validator=lambda values: rationale.validate_values(task["format"], values),
            label="rationale", json_decoder=rationale.decode_values)
    except Exception as exc:
        record.update(status="failed", failure={"type": type(exc).__name__, "message": str(exc)})
        if hasattr(exc, "evidence"):
            record["failure_evidence"] = exc.evidence
        controls.atomic_json(path, record)
        raise
    record.pop("pending_request")
    record.update(status="complete", response={"values": response.values,
        "response_id": response.response_id, "usage": asdict(response.usage),
        "reasoning_summaries": list(response.reasoning_summaries)})
    rationale.validate_artifact(record, parent, task=task, definition=definition)
    controls.atomic_json(path, record)
    return record


def run_probe(args, task, path, definition, parent, *, job_id: str):
    game = parent["game"]
    probe_design = definition["protocol_design"]
    context = controls.probe_context(game, agent=task["agent"], round_number=task["decision_round"],
        question=task["question"], design=probe_design, supported=args.treatment == "supported")
    client = client_for(args.base_url, seed=task["seed"], agent=task["agent"],
        action_schema=context["schema"] if task["question"] == "terminal_action" else None)
    history = context["messages"][:-1]
    previous_id = client.restore_history(history) if len(history) > 1 else None
    if task["question"] == "belief":
        response = client.create_categorical(instructions=context["instructions"], prompt=context["prompt"],
            previous_response_id=previous_id, schema_name=context["schema"]["name"],
            fields={"more_likely_correct": tuple(__import__("consensus_dynamics.gemma_departure_probe_v2", fromlist=["BELIEF_CHOICES"]).BELIEF_CHOICES)})
        values = response.values
    elif task["question"] == "confidence":
        response = _create_confidence(client, context, previous_id)
        values = response.values
    else:
        response = client.create_action(instructions=context["instructions"], prompt=context["prompt"],
            previous_response_id=previous_id, round_number=task["decision_round"])
        values = {"action": response.action}
    legacy = __import__("consensus_dynamics.gemma_departure_probe_v2", fromlist=["validate_values"])
    legacy.validate_values(task["question"], values)
    record = {"artifact_schema": "pnas_v8_belief_probe_v1", "experiment_id": EXPERIMENT_ID,
        "treatment": args.treatment,
        "protocol": v8.protocol_id(family=probe_design), "status": "complete", "task": task,
        "definition_sha256": controls.fingerprint(definition), "parent": controls.parent_reference(parent),
        "request_context": context, "serving": definition["serving"], "job_id": job_id,
        "code_commit": _commit(), "response": {"values": values, "response_id": response.response_id,
            "usage": asdict(response.usage), "reasoning_summaries": list(response.reasoning_summaries)}}
    controls.atomic_json(path, record)
    return record


def _create_confidence(client, context, previous_id, *, validator=None, label="confidence", json_decoder=None):
    """Use the existing vLLM client transport with the V8 registered schema name."""
    import json as json_module
    from types import SimpleNamespace
    from consensus_dynamics.core import ExperimentError, Usage
    from consensus_dynamics.vllm import VLLMResponseError

    messages = client._messages_for_turn(instructions=context["instructions"],
        prompt=context["prompt"], previous_response_id=previous_id)
    schema = context["schema"]
    payload = {"model": client.model, "messages": messages,
        "max_completion_tokens": client.max_output_tokens,
        "temperature": client.temperature, "top_p": client.top_p, "top_k": client.top_k,
        "seed": client._request_seed(messages), "include_reasoning": client.thinking,
        "response_format": {"type": "json_schema", "json_schema": {
            "name": schema["name"], "strict": schema["strict"], "schema": schema["schema"]}}}
    client._add_optional_sampling_parameters(payload)
    if client.thinking_interface in {"legacy", "qwen"}:
        payload["chat_template_kwargs"] = {"enable_thinking": client.thinking,
            "preserve_thinking": client.preserve_reasoning_history}
        if client.force_nonempty_content:
            payload["chat_template_kwargs"]["force_nonempty_content"] = True
    if client.reasoning_effort is not None:
        payload["reasoning_effort"] = client.reasoning_effort
    if client.thinking and client.thinking_token_budget is not None:
        payload["thinking_token_budget"] = client.thinking_token_budget
    request = urllib.request.Request(f"{client.base_url}/chat/completions",
        data=json_module.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": "Bearer local-vllm", "Content-Type": "application/json",
                 "User-Agent": "amos-stay-switch-vllm/1.0"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=client.timeout_seconds) as response:
            raw = json_module.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise ExperimentError(f"vLLM HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise ExperimentError(f"vLLM connection failed: {exc}") from exc
    evidence = client._response_evidence(raw)
    try:
        choices = raw["choices"]
        if type(choices) is not list or len(choices) != 1 or choices[0].get("finish_reason") != "stop":
            raise ValueError("confidence completion did not stop cleanly")
        message = choices[0]["message"]
        if type(message) is not dict or type(message.get("content")) is not str:
            raise ValueError("confidence assistant content is invalid")
        values = (json_decoder or json_module.loads)(message["content"])
        if validator is None:
            from consensus_dynamics.gemma_departure_probe_v2 import validate_values
            validate_values("confidence", values)
        else:
            validator(values)
        response_id = raw["id"]
        usage = raw["usage"]
        prompt_tokens, output_tokens = usage["prompt_tokens"], usage["completion_tokens"]
        details = usage.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens", 0)
        if (type(response_id) is not str or not response_id
                or any(type(x) is not int or x < 0 for x in (prompt_tokens, output_tokens, cached))
                or cached > prompt_tokens or output_tokens > client.max_output_tokens):
            raise ValueError("confidence response identity or usage is invalid")
        reasoning = client._reasoning_trace(message)
    except (KeyError, TypeError, ValueError) as exc:
        raise VLLMResponseError(f"invalid V8 {label} response: {exc}", evidence=evidence) from exc
    assistant = {"role": "assistant", "content": message["content"]}
    if client.thinking and client.preserve_reasoning_history and reasoning:
        assistant["reasoning"] = reasoning
    with client._lock:
        client._histories[response_id] = tuple(messages + [assistant])
    return SimpleNamespace(values=values, response_id=response_id,
        usage=Usage(prompt_tokens, cached, 0, output_tokens),
        reasoning_summaries=(reasoning,) if reasoning else ())


def main(argv=None) -> int:
    args = arguments(argv)
    plan = preflight(args)
    print(json.dumps({"mode": "run" if args.run else "preflight", **{k: v for k, v in plan.items() if k != "definition"}}, indent=2))
    if args.run:
        manifest, parents = input_manifest(args)
        result = run_campaign(args, plan, parents)
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
