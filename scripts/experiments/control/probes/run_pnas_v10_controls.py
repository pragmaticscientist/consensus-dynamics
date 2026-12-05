"""Gemma V10 Figure 2 controls, with fresh versioned outputs and native validation."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import json
import hashlib
import os
import time
from pathlib import Path
import random
import subprocess
from types import SimpleNamespace
from urllib.request import urlopen

from consensus_dynamics import gemma_departure_probe_v2 as questions
from consensus_dynamics import pnas_individual_v10 as v10
from consensus_dynamics.core import ExperimentError
from consensus_dynamics.experiment import assigned_initial_prompt, observation_prompt
from consensus_dynamics.gemma_departure_probe import first_event
from consensus_dynamics.gemma_masked_explorer import history_for_agent, observed_counts
from consensus_dynamics.gemma_supported_minority_probe import select_events
from consensus_dynamics.pnas_v8_controls import counts, round_from_calls
from consensus_dynamics.vllm import request_seed_for_round
from consensus_dynamics.vllm_model_registry import VLLM_MODEL_SPECS
from scripts.experiments.control.probes.pnas_v10_batch_invariant import (
    BATCH_INVARIANT_TAG, BATCH_INVARIANT_TAGS, MULTI_SHADOW_TAG, read_runtime,
)
from scripts.experiments.control.probes.run_pnas_v8_controls import _create_confidence, client_for
from scripts.experiments.pipelines import run_pnas_individual_v10_local as local
from scripts.experiments.control.probes._fixed_majority_runtime import build_fixed_majority_design, prepare_round
from consensus_dynamics.gemma_scripted_explorer import ASSIGNMENT_NAMESPACE
from consensus_dynamics.memory_treatments import NO_THINKING_HISTORY, LAST_STATE_ONLY

MODEL = "gemma4-31b"
CAUTION = "Avoid taking risks when choosing your action."
ANSWER_ONLY = "Return only the answer required by the output schema. Do not include an explanation or any additional text."
QUESTIONS = ("confidence", "terminal_action")
FAMILIES = ("fixed-shadow", "caution", "belief-probes", "scripted-parents", "memory", "unmasked-baseline")
MEMORY = (NO_THINKING_HISTORY, LAST_STATE_ONLY)
PARENT_SEEDS = (*v10.SEEDS, *(int.from_bytes(hashlib.sha256(
    f"gemma4_scripted_explorer_v1:replicate:{r}".encode()).digest()[:8], "big") >> 1
    for r in range(11, 51)))
FIGURE3_CONTRACT = Path(__file__).with_name("pnas_v10_figure3_contract.json")
CONTRACT = Path(__file__).with_name("pnas_v10_figure2_contract.json")
RERUN_TAG = "pnas-v10-fig2a-baseline-shadow-r1"
RERUN_TAGS = (RERUN_TAG, BATCH_INVARIANT_TAG)
RERUN_PARENT_SCHEMA = "pnas_v10_fig2a_parent_selection_v1"
RERUN_BASELINE_AUDIT_SCHEMA = "pnas_v10_fig2a_baseline_audit_v1"
BASELINE_UNION_SCHEMA = "pnas_v10_fig2a_batch_invariant_baseline_union_v1"
ORIGINAL_BATCH_INVARIANT_COMMIT = "0a8dd2d03366e8d6adb71ad7cd3c06ea68d8f161"
BASELINE_RECOVERY_IDS = frozenset(("support-04-rep-09", "support-04-rep-10"))
MULTI_FOCAL_COUNTS = {"two-focal": 2, "three-focal": 3}
FOCAL_ASSIGNMENT_NAMESPACE = "pnas_v10_nested_cyclic_focal_sets_v1"
BASELINE_RECOVERY_ENV = "AMOS_PNAS_V10_FIG2A_BASELINE_RECOVERY"


def probe_question(question):
    if question == "confidence":
        return v10.replace_once(questions.CONFIDENCE_QUESTION, questions.CONFIDENCE_OUTPUT, ANSWER_ONLY)
    if question == "terminal_action":
        return v10.replace_once(questions.TERMINAL_QUESTION,
            'Return only {"action": "stay"} or {"action": "switch"}.', questions.ACTION_ONLY)
    raise ValueError(f"unknown probe question: {question}")


def protocol(family, condition=None):
    if family == "fixed-shadow" and condition in MULTI_FOCAL_COUNTS:
        return f"pnas_v10_fixed_shadow_{condition.replace('-', '_')}_v1"
    if family == "unmasked-baseline" and condition is None:
        return "pnas_v10_unmasked_baseline_rerun_v1"
    if family == "scripted-parents" and condition is None:
        return "pnas_v10_scripted_parent_v1"
    if family == "memory" and condition in MEMORY:
        return f"pnas_v10_memory_{condition}_v1"
    if family == "belief-probes" and condition in ("departure", "supported"):
        return f"pnas_v10_{condition}_pre_switch_probe_v1"
    if family in ("fixed-shadow", "caution") and condition is None:
        return f"pnas_v10_{family.replace('-', '_')}_v1"
    raise ValueError("unregistered V10 Figure 2 condition")


def probe_schema(question, condition):
    schema = dict(questions.schema(question))
    schema["name"] = f"{protocol('belief-probes', condition)}_{question}"
    return schema


def contract():
    base = v10.role_instructions(False)
    return {
        "baseline_prompt_sha256": v10.fingerprint(base),
        "protocols": [protocol(family) for family in FAMILIES[:2]]
            + [protocol("belief-probes", condition) for condition in ("departure", "supported")],
        "caution_instruction": base + "\n\n" + CAUTION,
        "confidence_instruction": v10.replace_once(base, questions.ACTION_ONLY, ANSWER_ONLY),
        "questions": {q: probe_question(q) for q in QUESTIONS},
        "schemas": {c: {q: probe_schema(q, c) for q in QUESTIONS} for c in ("departure", "supported")},
        "selection": "prior fixed-shadow focal roster and V2 departure/supported selectors; two independent preswitch probes",
    }


def figure3_contract():
    return {"prompt_sha256": v10.fingerprint(v10.role_instructions(False)),
            "parent_protocol": protocol("scripted-parents"),
            "history_protocols": {c: protocol("memory", c) for c in MEMORY},
            "assignment_namespace": ASSIGNMENT_NAMESPACE,
            "focal_initially_correct": False,
            "parent_seeds": list(PARENT_SEEDS), "history_seeds": list(v10.SEEDS),
            "supports": [1, 2, 3, 4], "decision_rounds": 15}


def scripted_parents():
    parents = {}
    for rep, seed in enumerate(PARENT_SEEDS, 1):
        for support in range(1, 5):
            task_id = f"all-supports/n-10/support-{support:02d}/rep-{rep:02d}"
            assignment = build_fixed_majority_design(seed, assignment_namespace=ASSIGNMENT_NAMESPACE,
                initial_correct_support=support, focal_initially_correct=False)
            metadata = {"assignment": asdict(assignment), "support": support, "replicate": rep, "seed": seed}
            game = {"source_index": assignment.source_index, "correct_bit": assignment.correct_bit,
                    "seed": seed, "config": {"focal_agent": assignment.focal_index,
                    "majority_follower_indices": list(assignment.majority_follower_indices),
                    "prompt_version": "v10", "initial_correct_support": support},
                    "rounds": [{"round": 0, "origin": "assigned_initial_state",
                                "votes": list(assignment.initial_votes), "correct_support": support, "calls": []}]}
            parents[task_id] = ({"path": None, "sha256": local.sha256_json(metadata)}, game, assignment)
    return parents


def scripted_calls(task_id, game, prior):
    support = game["config"]["initial_correct_support"]
    assignment = build_fixed_majority_design(game["seed"], assignment_namespace=ASSIGNMENT_NAMESPACE,
        initial_correct_support=support, focal_initially_correct=False)
    return list(prepare_round(prior, assignment).scripted_calls)

def read_parents(manifest):
    frozen = json.loads(manifest.read_text())
    if frozen.get("schema_version") == RERUN_PARENT_SCHEMA:
        return read_rerun_parents(manifest, frozen)
    return read_original_parents(frozen)


def read_original_parents(frozen):
    audit_path = Path(frozen["audit"])
    if local.sha256_file(audit_path) != frozen["audit_sha256"]:
        raise ValueError("parent audit hash differs")
    audit = json.loads(audit_path.read_text())
    ids = {f"all-supports/n-10/support-{s:02d}/rep-{r:02d}" for s in range(1, 5) for r in range(1, 11)}
    if (audit["schema_version"] != "pnas_v10_native_terminal_audit_v1"
            or audit["logical_campaign"] != "all-supports/gemma4-31b/baseline"
            or not audit["native_validation"] or not audit["terminal_inputs"]
            or len(audit["valid_task_ids"]) != 100 or audit["failed_task_ids"]
            or audit["missing_task_ids"] or audit["unexpected_artifacts"]
            or len(frozen["parents"]) != 40 or {p["task_id"] for p in frozen["parents"]} != ids):
        raise ValueError("requires the complete audited V10 Gemma baseline and exact supports 1–4 slice")
    audited_hashes = {r["path"]: r["sha256"] for r in audit["inputs"]}
    parents = {}
    for row in frozen["parents"]:
        task_id = row["task_id"]
        path = Path(row["path"])
        selected = audit["tasks"][task_id]
        rep = int(task_id.rsplit("-", 1)[1])
        support = int(task_id.split("/")[2].rsplit("-", 1)[1])
        if (selected["status"] != "valid" or selected["paths"] != [str(path)]
                or selected["job_id"] != row["source_job"]
                or local.sha256_file(path) != row["sha256"] or audited_hashes[str(path)] != row["sha256"]):
            raise ValueError(f"parent does not match the audited artifact: {task_id}")
        game = json.loads(path.read_text())
        if (len(game["rounds"]) != 16 or game["seed"] != v10.SEEDS[rep-1]
                or game["rounds"][0]["votes"].count(game["correct_bit"]) != support):
            raise ValueError(f"parent scientific identity differs: {task_id}")
        focal = [a for a in range(10) if a != game["source_index"]]
        event = first_event(game)
        departure = [] if event is None else [
            {"agent": a, "decision_round": event[0]} for a in event[1]]
        supported = select_events(game)
        if (focal != row["focal_agents"] or departure != row["departure"]
                or [{"agent": e["agent"], "decision_round": e["departure_round"]} for e in supported]
                != row["supported"]):
            raise ValueError(f"native event derivation differs: {task_id}")
        parents[task_id] = (row, game, supported)
    return dict(sorted(parents.items()))


def rerun_baseline_cohort(audit, reference_path, *, original=False, recovery=False):
    definition_path = Path(audit["definition_path"])
    definition = json.loads(definition_path.read_text())
    if (local.sha256_json(definition) != audit["definition_sha256"]
            or ("definition_file_sha256" in audit
                and local.sha256_file(definition_path) != audit["definition_file_sha256"])):
        raise ValueError("rerun baseline definition hash differs")
    tag = definition["tag"]
    if tag not in RERUN_TAGS or ((original or recovery) and tag != BATCH_INVARIANT_TAG):
        raise ValueError("unregistered rerun baseline campaign")
    args = SimpleNamespace(family="unmasked-baseline", condition=None, model=MODEL,
        campaign_tag=tag, checkpoint=Path(definition["checkpoint"]),
        parent_manifest=reference_path, base_url="http://127.0.0.1:8000/v1",
        shard_index=0, shard_count=1, recover_baseline=recovery)
    expected, _ = plan(args)
    if original:
        expected["code_commit"] = ORIGINAL_BATCH_INVARIANT_COMMIT
    if (definition != expected or audit["source_commit"] != definition["code_commit"]
            or not str(audit["job_id"]).isdigit()):
        raise ValueError("rerun baseline definition or source differs")
    tasks = {task["id"]: task for task in definition["tasks"]}
    selected = {row["id"]: row for row in audit["valid"]}
    expected_ids = tasks.keys() - BASELINE_RECOVERY_IDS if original else tasks.keys()
    if selected.keys() != expected_ids or len(selected) != len(audit["valid"]):
        raise ValueError("rerun audit task roster differs")
    return {
        tasks[cell]["parent_task_id"]: (args, definition, tasks[cell], entry,
            definition_path.parent / "tasks" / f"{cell}.json", audit["job_id"])
        for cell, entry in selected.items()
    }


def read_rerun_parents(manifest, frozen):
    """Admit only a complete native baseline rerun with the original R0 grid."""
    reference_path = Path(frozen["reference_manifest"])
    if (local.sha256_file(reference_path) != frozen["reference_manifest_sha256"]
            or json.loads(reference_path.read_text()).get("schema_version") == RERUN_PARENT_SCHEMA):
        raise ValueError("rerun reference manifest differs or is itself a rerun")
    reference = read_parents(reference_path)
    audit_path = Path(frozen["audit"])
    if local.sha256_file(audit_path) != frozen["audit_sha256"]:
        raise ValueError("rerun parent audit hash differs")
    audit = json.loads(audit_path.read_text())
    if (audit["schema_version"] not in (RERUN_BASELINE_AUDIT_SCHEMA, BASELINE_UNION_SCHEMA)
            or audit.get("expected") != 40 or not audit.get("native_validation")
            or not audit.get("terminal_inputs") or not audit.get("scientific_complete")
            or audit.get("failed") or audit.get("missing") or audit.get("unexpected")
            or len(audit["valid"]) != 40 or len(frozen["parents"]) != 40
            or {row["task_id"] for row in frozen["parents"]} != set(reference)):
        raise ValueError("rerun parents require all forty native-valid baseline games")
    if audit["schema_version"] == BASELINE_UNION_SCHEMA:
        original, recovery = audit["cohorts"]
        selected = rerun_baseline_cohort(original, reference_path, original=True)
        recovered = rerun_baseline_cohort(recovery, reference_path, recovery=True)
        if (selected.keys() & recovered.keys() or original["job_id"] == recovery["job_id"]
                or original["batch_invariant_runtime"]["signature"]
                != recovery["batch_invariant_runtime"]["signature"]):
            raise ValueError("recovery cohorts overlap or serving differs")
        selected.update(recovered)
    else:
        selected = rerun_baseline_cohort(audit, reference_path)
    if (selected.keys() != reference.keys()
            or {row["id"]: row for row in audit["valid"]}
            != {entry["id"]: entry for _, _, _, entry, _, _ in selected.values()}):
        raise ValueError("rerun parent coverage differs from its audit")
    parents = {}
    for row in frozen["parents"]:
        task_id = row["task_id"]
        args, definition, task, entry, path, source_job = selected[task_id]
        if (frozen.get("campaign_tag", RERUN_TAG) != definition["tag"]
                or entry["parent_task_id"] != task_id or entry["path"] != str(path)
                or row["path"] != str(path) or entry["sha256"] != row["sha256"]
                or row["source_job"] != source_job or local.sha256_file(path) != row["sha256"]):
            raise ValueError(f"rerun parent does not match its native audit: {task_id}")
        game = json.loads(path.read_text())
        original, original_game, _ = reference[task_id]
        validate_record(args, definition, task, original_game, game)
        if (game["job_id"] != source_job or game["parent_path"] != original["path"]):
            raise ValueError(f"rerun parent execution identity differs: {task_id}")
        focal = [a for a in range(10) if a != game["source_index"]]
        event = first_event(game)
        departure = [] if event is None else [
            {"agent": a, "decision_round": event[0]} for a in event[1]]
        supported = select_events(game)
        if (row["focal_agents"] != focal or row["departure"] != departure
                or row["supported"] != [{"agent": event["agent"], "decision_round": event["departure_round"]}
                                        for event in supported]):
            raise ValueError(f"rerun parent event derivation differs: {task_id}")
        parents[task_id] = (row, game, supported)
    return dict(sorted(parents.items()))


def nested_focal_sets(agents, seed, size):
    """Use nine anchored windows of a frozen seed-specific seating order."""
    ordered = sorted(agents)
    if len(ordered) != 9 or len(set(ordered)) != 9 or size not in (2, 3):
        raise ValueError("the multi-focal shadow requires nine eligible seats")
    random.Random(f"{FOCAL_ASSIGNMENT_NAMESPACE}:{seed}").shuffle(ordered)
    cycle = ordered + ordered[:size - 1]
    return [(anchor, sorted(cycle[i:i + size])) for i, anchor in enumerate(ordered)]


def derive_tasks(args, parents):
    tasks = []
    for parent_id, (parent, game, supported) in parents.items():
        base = {"parent_task_id": parent_id, "parent_sha256": parent["sha256"], "seed": game["seed"]}
        stem = parent_id.removeprefix("all-supports/n-10/").replace("/", "-")
        if args.family == "fixed-shadow":
            size = MULTI_FOCAL_COUNTS.get(getattr(args, "condition", None))
            if size is None:
                tasks.extend({**base, "id": f"{stem}-focal-{a:02d}", "focal": a}
                             for a in parent["focal_agents"])
            else:
                tasks.extend(
                    {**base, "id": f"{stem}-k{size}-anchor-{anchor:02d}",
                     "anchor": anchor, "focal_agents": focal}
                    for anchor, focal in nested_focal_sets(parent["focal_agents"], game["seed"], size)
                )
        elif args.family in ("caution", "unmasked-baseline", "memory", "scripted-parents"):
            tasks.append({**base, "id": stem})
        else:
            events = parent["departure"] if args.condition == "departure" else [
                {**e, "decision_round": e["departure_round"]} for e in supported]
            for event in events:
                a, r = event["agent"], event["decision_round"]
                for question in QUESTIONS:
                    tasks.append({**base, "id": f"{stem}-a{a:02d}-r{r:02d}-{question}",
                                  "event": event, "question": question})
    if args.family == "fixed-shadow":
        shards = 4 if getattr(args, "campaign_tag", None) in BATCH_INVARIANT_TAGS else 2
        if len(tasks) != 360 or args.shard_count != shards or not 0 <= args.shard_index < shards:
            raise ValueError(f"shadow requires {shards} {360 // shards}-game shards")
        tasks = tasks[args.shard_index::shards]
    elif (args.shard_index, args.shard_count) != (0, 1):
        raise ValueError("caution and each probe condition require one shard")
    if not tasks or len(tasks) != len({t["id"] for t in tasks}):
        raise ValueError("empty or duplicate task selection")
    return tasks


def game_request(family, task, game, votes, agent, round_number):
    source = game["source_index"]
    true_counts = counts(votes, agent)
    if agent == source:
        return {"agent": agent, "is_source": True, "decision_type": "fixed_source_policy",
                "policy": "fixed_correct_source", "agree_count": true_counts[0],
                "disagree_count": true_counts[1], "action": "stay"}
    visible = true_counts
    if family == "fixed-shadow":
        focal_agents = task.get("focal_agents")
        if focal_agents is None:
            focal = task["focal"]
            visible = observed_counts(votes, agent, focal=focal, source=source,
                                      shadow=game["rounds"][0]["votes"][focal])
        elif agent not in focal_agents:
            displayed = list(votes)
            initial = game["rounds"][0]["votes"]
            for focal in focal_agents:
                displayed[focal] = initial[focal]
            visible = counts(displayed, agent)
    formatter = assigned_initial_prompt if round_number == 1 else observation_prompt
    instruction = v10.role_instructions(False)
    if family == "caution":
        instruction += "\n\n" + CAUTION
    return {"agent": agent, "is_source": False, "decision_type": "llm",
            "agree_count": visible[0], "disagree_count": visible[1],
            "true_agree_count": true_counts[0], "true_disagree_count": true_counts[1],
            "instructions": instruction, "prompt": formatter(*visible, population_size=10, prompt_version="v10"),
            "request_seed": request_seed_for_round(sampling_seed=task["seed"], agent_index=agent,
                                                   round_number=round_number)}


def probe_context(task, game, condition):
    question = task["question"]
    event = task["event"]
    agent, r = event["agent"], event["decision_round"]
    prefix = game["rounds"][:r]
    agree, disagree = counts(prefix[-1]["votes"], agent)
    if condition == "departure" and (agree, disagree) != (8, 1):
        raise ValueError("departure requires the original 8/1 observation")
    opening = ("Before your first decision, the experiment assigned your initial opinion in round 0. "
               if r == 1 else "In the immediately preceding round, you held your current opinion. ")
    opening += f"Among the other nine participants, {agree} agreed with you and {disagree} disagreed with you."
    instructions = v10.role_instructions(False)
    if question == "confidence":
        instructions = v10.replace_once(instructions, questions.ACTION_ONLY, ANSWER_ONLY)
    history = history_for_agent(prefix, agent)
    if history:
        history[0]["content"] = instructions
    else:
        history = [{"role": "system", "content": instructions}]
    prompt = opening + "\n\n" + probe_question(question)
    return {"instructions": instructions, "prompt": prompt,
            "messages": [*history, {"role": "user", "content": prompt}],
            "schema": probe_schema(question, condition),
            "source_prefix_sha256": local.sha256_json(prefix),
            "request_seed": request_seed_for_round(sampling_seed=task["seed"], agent_index=agent, round_number=r)}


def plan(args):
    figure3 = args.family in ("memory", "scripted-parents")
    if figure3:
        if args.model != MODEL or args.campaign_tag != "pnas-v10-figure3-r1":
            raise ValueError("requires the registered V10 Gemma Figure 3 campaign")
        if json.loads(FIGURE3_CONTRACT.read_text()) != figure3_contract():
            raise ValueError("Figure 3 frozen treatment contract differs")
        multi = False
    else:
        rerun = args.campaign_tag in RERUN_TAGS
        multi = args.campaign_tag == MULTI_SHADOW_TAG
        if (args.model != MODEL or args.campaign_tag not in ("pnas-v10-figure2-r1", MULTI_SHADOW_TAG, *RERUN_TAGS)
                or (args.family == "unmasked-baseline" and not rerun)
                or (rerun and args.family not in ("unmasked-baseline", "fixed-shadow"))
                or multi != (args.family == "fixed-shadow" and args.condition in MULTI_FOCAL_COUNTS)):
            raise ValueError("requires the approved V10 Figure 2 Gemma campaign")
        if rerun:
            selection = json.loads(args.parent_manifest.read_text())
            rerun_parent = selection.get("schema_version") == RERUN_PARENT_SCHEMA
            if rerun_parent != (args.family == "fixed-shadow"):
                raise ValueError("new shadows require the audited rerun baseline parents")
            if rerun_parent and selection.get("campaign_tag", RERUN_TAG) != args.campaign_tag:
                raise ValueError("shadow and baseline serving campaigns differ")
    v10.check_prompt_contract()
    if json.loads(CONTRACT.read_text()) != contract():
        raise ValueError("Figure 2 prompt contract mismatch")
    name = protocol(args.family, args.condition)
    local._validate_loopback_base_url(args.base_url)
    revision, snapshot = local._validate_snapshot(args.checkpoint)
    parents = scripted_parents() if args.family == "scripted-parents" else read_parents(args.parent_manifest)
    tasks = derive_tasks(args, parents)
    if getattr(args, "recover_baseline", False):
        if args.family != "unmasked-baseline" or args.campaign_tag != BATCH_INVARIANT_TAG:
            raise ValueError("selected recovery is registered only for the batch-invariant baseline")
        tasks = [task for task in tasks if task["id"] in BASELINE_RECOVERY_IDS]
        if {task["id"] for task in tasks} != BASELINE_RECOVERY_IDS:
            raise ValueError("registered recovery coordinates are absent")
    profile = local.serving_config_for_family(
        "all-supports" if multi or args.family in ("caution", "memory", "scripted-parents") else "scripted-mixtures",
        MODEL)
    if args.family == "scripted-parents":
        profile = replace(profile, profile_id="", parallel_games=20)
    bindings = {}
    for task in tasks:
        _, game, _ = parents[task["parent_task_id"]]
        if args.family == "belief-probes":
            bindings[task["id"]] = local.sha256_json(probe_context(task, game, args.condition))
        else:
            bindings[task["id"]] = local.sha256_json([
                game_request(args.family, task, game, game["rounds"][0]["votes"], a, 1) for a in range(10)])
    definition = {"schema_version": "pnas_v10_figure3_definition_v1" if figure3 else "pnas_v10_figure2_definition_v1", "protocol": name,
                  "model": MODEL, "condition": args.condition, "family": args.family, "tag": args.campaign_tag,
                  "shard": [args.shard_index, args.shard_count], "parent_manifest": str(args.parent_manifest) if args.parent_manifest else None,
                  "parent_manifest_sha256": local.sha256_file(args.parent_manifest) if args.parent_manifest else None,
                  "contract_sha256": local.sha256_file(FIGURE3_CONTRACT if figure3 else CONTRACT), "bindings": bindings,
                  "checkpoint": str(args.checkpoint), "checkpoint_revision": revision, "checkpoint_hashes": snapshot,
                  "serving": asdict(profile), "code_commit": subprocess.check_output(
                      ["git", "rev-parse", "HEAD"], text=True).strip(),
                  "tasks": tasks}
    if args.campaign_tag in BATCH_INVARIANT_TAGS:
        definition["serving"]["batch_invariant"] = True
    if multi:
        definition["focal_assignment"] = FOCAL_ASSIGNMENT_NAMESPACE
    return definition, parents


def play_game(args, task, game, record, path):
    source = game["source_index"]
    agents = [a for a in range(10) if a != source]
    if args.family == "scripted-parents":
        agents = [game["config"]["focal_agent"]]
    if args.family == "memory":
        from consensus_dynamics.vllm import MEMORY_TREATMENTS
        if args.condition not in MEMORY_TREATMENTS:
            raise ValueError("unregistered history filter")
    clients = {a: local.build_client(MODEL, args.base_url, task["seed"], a,
               memory_condition=args.condition if args.family == "memory" else None) for a in agents}
    previous = dict.fromkeys(agents)
    record["rounds"] = [game["rounds"][0]]

    def request(agent, inputs, round_number):
        response = clients[agent].create_action(instructions=inputs["instructions"],
            prompt=inputs["prompt"], previous_response_id=previous[agent], round_number=round_number)
        previous[agent] = response.response_id
        return {**inputs, "action": response.action, "response_id": response.response_id,
                "usage": asdict(response.usage), "reasoning_summaries": list(response.reasoning_summaries)}

    with ThreadPoolExecutor(max_workers=9) as pool:
        for r in range(1, 16):
            votes = record["rounds"][-1]["votes"]
            fixed = (scripted_calls(task["id"], game, votes) if args.family == "scripted-parents"
                     else [game_request(args.family, task, game, votes, source, r)])
            inputs = {a: game_request(args.family, task, game, votes, a, r) for a in agents}
            futures = {a: pool.submit(request, a, inputs[a], r) for a in agents}
            calls, errors = [], []
            for a, future in futures.items():
                try:
                    calls.append(future.result())
                except Exception as exc:
                    errors.append({"agent": a, "error": f"{type(exc).__name__}: {exc}"})
            if errors:
                record["pending_round"] = {"round": r, "calls": calls, "errors": errors}
                raise ExperimentError("round has one or more failed live requests")
            record["rounds"].append(round_from_calls(
                votes, source_index=source, correct_bit=game["correct_bit"], round_number=r,
                focal_call=fixed[0], scripted_calls=[*fixed[1:], *calls], origin=args.family))
            local.atomic_json(path, record)
            print(f"{task['id']} R{r} complete", flush=True)


def run_probe(args, task, game, record):
    context = probe_context(task, game, args.condition)
    question = task["question"]
    agent, r = task["event"]["agent"], task["event"]["decision_round"]
    client = client_for(args.base_url, seed=task["seed"], agent=agent,
                        action_schema=context["schema"] if question == "terminal_action" else None)
    history = context["messages"][:-1]
    previous = client.restore_history(history) if len(history) > 1 else None
    record["request_context"] = context
    if question == "confidence":
        response = _create_confidence(client, context, previous)
        values = response.values
    else:
        response = client.create_action(instructions=context["instructions"], prompt=context["prompt"],
                                        previous_response_id=previous, round_number=r)
        values = {"action": response.action}
    questions.validate_values(question, values)
    record["response"] = {"values": values, "response_id": response.response_id,
                          "usage": asdict(response.usage),
                          "reasoning_summaries": list(response.reasoning_summaries)}


def validate_response(response):
    if not isinstance(response["response_id"], str) or not response["response_id"]:
        raise ValueError("missing response identity")
    usage = response["usage"]
    if not usage or any(type(value) is not int or value < 0 for value in usage.values()):
        raise ValueError("invalid token accounting")
    traces = response["reasoning_summaries"]
    if not isinstance(traces, list) or len(traces) > 1 or any(not isinstance(t, str) for t in traces):
        raise ValueError("invalid native reasoning history")


def validate_record(args, definition, task, game, value):
    figure3 = args.family in ("memory", "scripted-parents")
    schema = "pnas_v10_figure3_artifact_v1" if figure3 else "pnas_v10_figure2_artifact_v1"
    if figure3 and (value.get("config") != game.get("config") or value.get("seed") != game["seed"]
                    or value.get("source_index") != game["source_index"] or value.get("correct_bit") != game["correct_bit"]
                    or value.get("memory_condition") != (args.condition if args.family == "memory" else None)):
        raise ValueError("Figure 3 artifact treatment or assignment differs")
    if (value["schema_version"] != schema or value["status"] != "complete"
            or value["task"] != task or value["protocol"] != definition["protocol"]
            or value["definition_sha256"] != local.sha256_json(definition)):
        raise ValueError("record identity or definition differs")
    if args.family == "unmasked-baseline" and value.get("seed") != task["seed"]:
        raise ValueError("rerun baseline seed differs")
    if (args.family == "unmasked-baseline" or "focal_agents" in task) and (
            value["source_index"] != game["source_index"] or value["correct_bit"] != game["correct_bit"]):
        raise ValueError("source or correct opinion differs from the native parent")
    if args.family == "belief-probes":
        if value["request_context"] != probe_context(task, game, args.condition):
            raise ValueError("probe request differs from the isolated parent history")
        validate_response(value["response"])
        questions.validate_values(task["question"], value["response"]["values"])
        return
    rounds = value["rounds"]
    if len(rounds) != 16 or rounds[0] != game["rounds"][0]:
        raise ValueError("game does not preserve assigned R0 and all fifteen decisions")
    source, correct = game["source_index"], game["correct_bit"]
    for r, row in enumerate(rounds[1:], 1):
        prior = rounds[r-1]["votes"]
        calls = row["calls"]
        if [c["agent"] for c in calls] != list(range(10)):
            raise ValueError("wrong participant roster")
        fixed = ({c["agent"]: c for c in scripted_calls(task["id"], game, prior)}
                 if args.family == "scripted-parents" else {})
        for a, call in enumerate(calls):
            if a in fixed:
                if call != fixed[a]:
                    raise ValueError("scripted follower or source deviated from its fixed rule")
                continue
            expected = game_request(args.family, task, game, prior, a, r)
            if any(call.get(k) != v for k, v in expected.items()) or call["action"] not in ("stay", "switch"):
                raise ValueError("invalid action or mismatched observation")
            if a != source:
                validate_response(call)
        if row != round_from_calls(prior, source_index=source, correct_bit=correct, round_number=r,
                                  focal_call=calls[source], scripted_calls=calls[:source]+calls[source+1:],
                                  origin=args.family):
            raise ValueError("incorrect synchronous state transition")


def healthy(base_url):
    for _ in range(3):
        try:
            with urlopen(base_url.removesuffix("/v1") + "/health", timeout=5) as response:
                if response.status == 200:
                    return True
        except OSError:
            pass
        time.sleep(2)
    return False


def run(args, definition, parents, root):
    local._validate_live_server(args.base_url, MODEL)
    root.mkdir(parents=True, exist_ok=False)
    local.atomic_json(root / "definition.json", definition, exclusive=True)
    (root / "tasks").mkdir()
    outcomes = []

    def execute(task):
        parent, game, _ = parents[task["parent_task_id"]]
        path = root / "tasks" / (task["id"] + ".json")
        record = {"schema_version": "pnas_v10_figure2_artifact_v1", "status": "started",
                  "task": task, "protocol": definition["protocol"], "parent_path": parent["path"],
                  "source_index": game["source_index"], "correct_bit": game["correct_bit"],
                  "job_id": args.job_id, "definition_sha256": local.sha256_json(definition)}
        if args.family == "unmasked-baseline":
            record["seed"] = task["seed"]
        elif args.family in ("memory", "scripted-parents"):
            record.update(schema_version="pnas_v10_figure3_artifact_v1", config=game["config"],
                          seed=game["seed"], memory_condition=args.condition if args.family == "memory" else None)
        local.atomic_json(path, record, exclusive=True)
        can_continue = True
        try:
            if args.family == "belief-probes":
                run_probe(args, task, game, record)
            else:
                play_game(args, task, game, record, path)
            record["status"] = "complete"
            validate_record(args, definition, task, game, record)
        except Exception as exc:
            record.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                          server_healthy=healthy(args.base_url))
            can_continue = isinstance(exc, ExperimentError) and record["server_healthy"]
        local.atomic_json(path, record)
        print(f"{task['id']} {record['status']}", flush=True)
        return {"id": task["id"], "status": record["status"], "path": str(path),
                "continue": can_continue}

    def manifest(status):
        local.atomic_json(root / "job-manifest.json", {
            "job_id": args.job_id, "protocol": definition["protocol"], "status": status,
            "definition_sha256": local.sha256_json(definition), "scheduled": len(definition["tasks"]),
            "complete": sum(r["status"] == "complete" for r in outcomes),
            "failed": sum(r["status"] == "failed" for r in outcomes), "outcomes": outcomes,
            "without_final_outcome": len(definition["tasks"])-len(outcomes), "known_api_cost_usd": 0})

    manifest("running")
    workers = definition["serving"]["parallel_games"]
    deadline = local._deadline(args.job_id) if args.campaign_tag == MULTI_SHADOW_TAG else None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(definition["tasks"]), workers):
            if deadline is not None and time.time() + 1800 >= deadline:
                break
            batch = list(pool.map(execute, definition["tasks"][i:i+workers]))
            outcomes.extend(batch)
            manifest("running")
            if not all(entry["continue"] for entry in batch):
                break
    complete = len(outcomes) == len(definition["tasks"]) and all(r["status"] == "complete" for r in outcomes)
    manifest("complete" if complete else "incomplete")
    return 0 if complete else 1


def audit(args, definition, parents, root):
    missing, failed, valid = [], [], []
    if (root / "definition.json").exists() and local.sha256_json(json.loads((root / "definition.json").read_text())) != local.sha256_json(definition):
        raise ValueError("recorded task definition differs from reconstructed native definition")
    expected_paths = set()
    for task in definition["tasks"]:
        path = root / "tasks" / (task["id"] + ".json")
        expected_paths.add(path)
        if not path.is_file():
            missing.append(task["id"])
            continue
        try:
            value = json.loads(path.read_text())
            _, game, _ = parents[task["parent_task_id"]]
            validate_record(args, definition, task, game, value)
            valid.append({"id": task["id"], "path": str(path), "sha256": local.sha256_file(path)})
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            failed.append({"id": task["id"], "error": str(exc)})
    found = set((root / "tasks").glob("*"))
    return {"protocol": definition["protocol"], "shard": definition["shard"],
            "expected": len(expected_paths), "valid": valid, "failed": failed, "missing": missing,
            "unexpected": sorted(str(path) for path in found - expected_paths)}


def main():
    import sys
    if "--family" in sys.argv and sys.argv[sys.argv.index("--family") + 1] in ("arrivals", "withdrawals"):
        from .run_pnas_v10_figure3_forks import main as fork_main
        return fork_main()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--condition", choices=("departure", "supported", *MULTI_FOCAL_COUNTS, *MEMORY))
    parser.add_argument("--model", required=True)
    parser.add_argument("--campaign-tag", required=True)
    parser.add_argument("--job-id")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--parent-manifest", type=Path)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--probe-version", choices=("v3",), default="v3")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--run", action="store_true", help="execute the registered Slurm workload")
    modes.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    args.recover_baseline = os.environ.get(BASELINE_RECOVERY_ENV) == "1"
    if (args.parent_manifest is None) != (args.family == "scripted-parents"):
        parser.error("only scripted parents omit the audited parent manifest")
    definition, parents = plan(args)
    root = args.output_root / MODEL / f"shard-{args.shard_index}"
    if args.audit:
        report = audit(args, definition, parents, root)
        report.update(native_validation=True,
                      scientific_complete=not any(report[k] for k in ("failed", "missing", "unexpected")))
        if args.family in ("unmasked-baseline", "fixed-shadow"):
            job = json.loads((root / "job-manifest.json").read_bytes())["job_id"]
            from scripts.experiments.pipelines.pnas_v10_controller import terminal_job
            terminal_job(job)
            report.update(terminal_inputs=True, job_id=job)
        if args.family == "unmasked-baseline":
            definition_path = root / "definition.json"
            parent_ids = {task["id"]: task["parent_task_id"] for task in definition["tasks"]}
            report["valid"] = [dict(row, parent_task_id=parent_ids[row["id"]]) for row in report["valid"]]
            report.update(schema_version=RERUN_BASELINE_AUDIT_SCHEMA,
                          definition_path=str(definition_path),
                          definition_file_sha256=local.sha256_file(definition_path),
                          definition_sha256=local.sha256_json(definition),
                          source_commit=definition["code_commit"])
        print(json.dumps(report))
        return 0
    if root.exists():
        raise ValueError(f"fresh output root required: {root}")
    ready_path = os.environ.get("AMOS_PNAS_V10_FIGURE2_READY")
    if ready_path:
        ready = json.loads(Path(ready_path).read_text())
        if args.campaign_tag == MULTI_SHADOW_TAG:
            key = f"{args.condition}-{args.shard_index}"
        else:
            key = (f"shadow-{args.shard_index}" if args.family == "fixed-shadow"
                   else args.condition or args.family)
        binding = ready["definitions"][key]
        if binding["sha256"] != local.sha256_json(definition) or binding["outputs"] != str(root):
            raise ValueError("native run differs from the CPU ready proof")
    if args.preflight:
        print(json.dumps(definition))
        return 0
    if not ready_path or not args.job_id or args.job_id != os.environ.get("SLURM_JOB_ID"):
        raise ValueError("live Figure 2 collection requires its registered Slurm allocation")
    serving = definition["serving"]
    if (os.environ.get("AMOS_SERVING_PROFILE") != serving["profile_id"]
            or os.environ.get("MAX_PARALLEL_GAMES") != str(serving["parallel_games"])
            or os.environ.get("MAX_NUM_SEQS") != str(serving["max_num_seqs"])
            or os.environ.get("AMOS_VLLM_EXECUTION_MODE") != "compiled"):
        raise ValueError("allocated serving profile differs from the native definition")
    if args.campaign_tag in BATCH_INVARIANT_TAGS:
        if os.environ.get("VLLM_BATCH_INVARIANT") != "1":
            raise ValueError("this campaign requires VLLM_BATCH_INVARIANT=1")
        runtime = read_runtime(Path(os.environ["AMOS_PNAS_V10_BATCH_PROOF"]), args.job_id)
        if (args.family == "fixed-shadow" or args.recover_baseline) and runtime != ready["batch_invariant_runtime"]:
            raise ValueError("live server serving configuration differs from the audited baseline")
    return run(args, definition, parents, root)


if __name__ == "__main__":
    raise SystemExit(main())
