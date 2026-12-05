"""V10 focal arrival and withdrawal windows using the published selection rules."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import subprocess

from consensus_dynamics import pnas_v8_controls as mechanics
from consensus_dynamics.core import ExperimentError
from consensus_dynamics.gemma_masked_explorer import history_for_agent
from . import run_pnas_v10_controls as controls
from scripts.experiments.pipelines import run_pnas_individual_v10_local as local

MODEL = controls.MODEL
TAG = "pnas-v10-figure3-forks-r2-20261126"
PROTOCOL = "pnas_v10_scripted_fork_v1"
ARMS = ("withdraw_one", "withdraw_both", "withdraw_consecutive")
V10 = {"prompt_version": "v10"}


def read(path, digest=None):
    path = Path(path)
    if digest and local.sha256_file(path) != digest:
        raise ValueError(f"Hash mismatch: {path}")
    return json.loads(path.read_text())


def inputs(manifest, kind):
    source = read(manifest)
    if source["kind"] != kind:
        raise ValueError("Unexpected campaign input kind")
    parents = {}
    for ref in source["audits"]:
        d = read(ref["path"], ref["sha256"])
        if d["native_validation"] is not True or d["scientific_complete"] is not True:
            raise ValueError("Forks require complete native upstream audits")
        if len(d["valid"]) != d["expected"]:
            raise ValueError("Source audit has incomplete coverage")
        for item in d["valid"]:
            value = read(item["path"], item["sha256"])
            game = value if kind == "scripted-parents" else value["branches"]["keep"]
            task = game["task"]
            if kind == "scripted-parents":
                parent_id = item["id"]
                support, rep = (int(x) for x in parent_id.split("-")[1::2])
                if game["protocol"] != controls.protocol("scripted-parents") or game["status"] != "complete":
                    raise ValueError("Ineligible scripted-parent artifact")
            else:
                parent_id = task["task_id"]
                support, rep = task["support"], task["replicate"]
                if game["protocol"] != PROTOCOL:
                    raise ValueError("Ineligible arrival artifact")
            if parent_id in parents or game["config"]["prompt_version"] != "v10":
                raise ValueError("Invalid or duplicate V10 upstream history")
            parents[parent_id] = {**item, "game": game, "meta": {
                "support": support, "replicate": rep, "seed": game["seed"]}}
    if kind == "scripted-parents" and {(r["meta"]["support"],r["meta"]["replicate"])
            for r in parents.values()} != {(s,r) for s in range(1,5) for r in range(1,51)}:
        raise ValueError("Incorrect scripted-parent schedule")
    return parents


def derive(args, parents):
    if args.family == "arrivals":
        return mechanics.figure2_arrival_tasks(parents, treatment=args.condition, **V10)
    tasks, censored = [], []
    if args.condition == "support-cycle":
        for candidate in mechanics.first_entry_candidates(parents, **V10):
            for pattern, minimum in (("together", 2), ("consecutive", 3)):
                row = {**candidate, "arrival_pattern": pattern,
                       "task_id": f"{candidate['task_id']}/{pattern}"}
                if candidate["entry_round"] + minimum <= 13:
                    tasks.append(row)
                else:
                    censored.append({**row, "reason": "no_two_followups_within_R15"})
        return tasks, censored
    for pid, parent in sorted(parents.items()):
        game = parent["game"]
        t = game["task"]
        pattern = t["treatment"]
        if pattern not in ("simultaneous", "staggered"):
            raise ValueError("Sweep requires both two-arrival cohorts")
        checkpoints, reasons = mechanics.arrival_withdrawal_checkpoints(
            game, fork_round=t["fork_round"], explorers=t["explorer_agents"], pattern=pattern, **V10)
        for q in checkpoints:
            tasks.append({**parent["meta"], "task_id": f"{pid}/withdrawal-q-{q:02d}",
                "parent_task_id": pid, "checkpoint_round": q, "companions": t["explorer_agents"],
                "arrival_pattern": pattern, "source_sha256": parent["sha256"]})
        if not checkpoints:
            censored.append({"parent_task_id": pid, "reasons": dict(reasons)})
    return tasks, censored


def plan(args):
    controls.v10.check_prompt_contract()
    local._validate_loopback_base_url(args.base_url)
    revision, hashes = local._validate_snapshot(args.checkpoint)
    parent_kind = "arrivals" if args.condition == "sweep" else "scripted-parents"
    parents = inputs(args.parent_manifest, parent_kind)
    tasks, censored = derive(args, parents)
    ids = [t["task_id"] for t in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate planned fork IDs")
    serving = replace(local.serving_config_for_family("all-supports", MODEL),
                      profile_id="", parallel_games=20)
    return {"protocol": PROTOCOL, "prompt_version": "v10", "condition": args.condition, "model": MODEL,
            "tag": args.campaign_tag, "family": args.family, "source_path": str(args.parent_manifest),
            "source_sha256": local.sha256_file(args.parent_manifest), "checkpoint_revision": revision,
            "checkpoint_hashes": hashes, "serving": asdict(serving), "tasks": tasks, "censored": censored,
            "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}, parents


def focal_call(game, r, focal):
    return game["rounds"][r]["calls"][focal]


def continue_game(args, task, parent, *, alterations, intervention, last_round, window=None,
                  shared=None, recorded=None, snapshots=None, arm="keep"):
    focal = parent["config"]["focal_agent"]
    source, correct = parent["source_index"], parent["correct_bit"]
    config = parent["config"]
    persistent = set(alterations.get("arrivals", {})) | set(alterations.get("departures", {}))
    persistent |= set(alterations.get("persistent", ()))
    result = {"status": "window_complete", "protocol": PROTOCOL, "config": config, "seed": task["seed"],
              "task": task, "source_index": source, "correct_bit": correct,
              "rounds": list(parent["rounds"][:intervention])}
    rounds = result["rounds"]
    if snapshots is not None:
        snapshots[arm] = result
    client = None
    previous = None
    for r in range(intervention, last_round + 1):
        if r > intervention and window is not None and r > window(result, task, **V10):
            break
        votes = rounds[-1]["votes"]
        request = controls.game_request(args.family, task, parent, votes, focal, r)
        origin = "synchronous_action"
        if r in alterations.get("withdrawals", {}).values():
            origin = "scripted_support_withdrawal"
        elif (r in alterations.get("arrivals", {}).values()
              or r in alterations.get("departures", {}).values()):
            origin = "scripted_arrival"
        if r == intervention:
            call = focal_call(parent, r, focal)
        elif shared is not None and r == intervention + 1:
            call = shared
        elif recorded is not None:
            call = focal_call(recorded, r, focal)
        else:
            if client is None:
                client = local.build_client(MODEL, args.base_url, task["seed"], focal)
                previous = client.restore_history(history_for_agent(rounds, focal))
            response = client.create_action(instructions=request["instructions"], prompt=request["prompt"],
                                            previous_response_id=previous, round_number=r)
            previous = response.response_id
            call = {**request, "action": response.action, "response_id": response.response_id,
                    "usage": asdict(response.usage), "reasoning_summaries": list(response.reasoning_summaries)}
        if any(call.get(k) != v for k, v in request.items()) or call["action"] not in ("stay", "switch"):
            raise ValueError("Focal action or request differs from the V10 history")
        controls.validate_response(call)
        _, scripted = mechanics.scripted_actions(votes, source_index=source, correct_bit=correct,
            focal_index=focal, round_number=r, majority_followers=config["majority_follower_indices"],
            departure_rounds=alterations.get("departures"), arrival_rounds=alterations.get("arrivals"),
            withdrawal_rounds=alterations.get("withdrawals"), persistent=persistent)
        rounds.append(mechanics.round_from_calls(votes, source_index=source, correct_bit=correct,
            round_number=r, focal_call=call, scripted_calls=scripted, origin=origin))
    return result


def withdraw(args, task, keep, q, companions, recorded, prefix, snapshots):
    all_arms = {}
    for arm, second_round in zip(ARMS, (None, q, q+1)):
        departures = {companions[0]: q}
        if second_round is not None:
            departures[companions[1]] = second_round
        shared = focal_call(all_arms[ARMS[0]], q+1, keep["config"]["focal_agent"]) if second_round == q+1 else None
        key = f"{prefix}{arm}"
        all_arms[arm] = continue_game(args, task, keep, alterations={"withdrawals": departures,
            "persistent": companions}, intervention=q, last_round=q+2, shared=shared,
            recorded=recorded[key] if recorded is not None else None, snapshots=snapshots, arm=key)
    return {f"{prefix}{arm}": game for arm, game in all_arms.items()}


def play(args, task, parent, recorded=None, *, snapshots=None):
    get_record = lambda key: recorded[key] if recorded is not None else None
    if args.family == "arrivals":
        fork, explorers = task["fork_round"], task["explorer_agents"]
        departures = {agent: fork + (index if task["treatment"] == "staggered" else 0)
                      for index, agent in enumerate(explorers)}
        keep = continue_game(args, task, parent, alterations={"departures": departures},
            intervention=fork, last_round=task["collect_through_round"],
            window=mechanics.figure2_arrival_end, recorded=get_record("keep"), snapshots=snapshots)
        return {"keep": keep}
    if args.condition == "sweep":
        return withdraw(args, task, parent, task["checkpoint_round"], task["companions"], recorded, "", snapshots)
    entry, companions = task["entry_round"], task["companions"]
    fork = entry + 1
    task = {**task, "fork_round": fork}
    arrivals = {companions[0]: fork, companions[1]: fork + (task["arrival_pattern"] == "consecutive")}
    keep = continue_game(args, task, parent, alterations={"arrivals": arrivals}, intervention=fork,
        last_round=15, window=mechanics.figure2_support_cycle_end, recorded=get_record("keep"), snapshots=snapshots)
    checkpoints, _ = mechanics.support_cycle_checkpoints(keep, task, arrival_pattern=task["arrival_pattern"], **V10)
    branches = {"keep": keep}
    for item in checkpoints:
        q = item["checkpoint_round"]
        branches.update(withdraw(args, task, keep, q, companions, recorded, f"q-{q:02d}/", snapshots))
    return branches


def path_for(root, task):
    return (root / "tasks" / task["task_id"]).with_suffix(".json")


def validate(args, definition_hash, task, parent, record):
    if (record["status"] != "complete" or task != record["task"] or record["definition_sha256"] != definition_hash
            or parent["sha256"] != record["parent_sha256"]
            or play(args, task, parent["game"], record["branches"]) != record["branches"]):
        raise ValueError("Artifact does not replay the selected V10 window")


def run(args, definition, parents, root):
    local._validate_live_server(args.base_url, MODEL)
    root.mkdir(parents=True, exist_ok=False)
    local.atomic_json(root / "definition.json", definition, exclusive=True)
    digest = local.sha256_json(definition)
    outcomes = []
    def execute(task):
        path = path_for(root, task)
        parent = parents[task["parent_task_id"]]
        record = {"task": task, "definition_sha256": digest, "parent_sha256": parent["sha256"],
                  "status": "started", "job_id": args.job_id}
        local.atomic_json(path, record, exclusive=True)
        keep_going = True
        partial_windows = {}
        try:
            record.update(status="complete", branches=play(args, task, parent["game"], snapshots=partial_windows))
            validate(args, digest, task, parent, record)
        except Exception as exc:
            record.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                          partial_windows=partial_windows, server_healthy=controls.healthy(args.base_url))
            keep_going = isinstance(exc, ExperimentError) and record["server_healthy"]
        local.atomic_json(path, record)
        print(task["task_id"], record["status"], flush=True)
        return {"id": task["task_id"], "status": record["status"], "continue": keep_going}

    def manifest(status):
        local.atomic_json(root / "job-manifest.json", {"job_id": args.job_id, "status": status,
            "scheduled": len(definition["tasks"]), "outcomes": outcomes, "known_api_cost_usd": 0})

    manifest("running")
    workers = definition["serving"]["parallel_games"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(definition["tasks"]), workers):
            done = list(pool.map(execute, definition["tasks"][i:i+workers]))
            outcomes.extend(done)
            manifest("running")
            if not all(item["continue"] for item in done):
                break
    complete = len(outcomes) == len(definition["tasks"]) and all(r["status"] == "complete" for r in outcomes)
    manifest("complete" if complete else "incomplete")
    return 0 if complete else 1


def audit(args, definition, parents, root):
    valid, failed, missing, expected = [], [], [], set()
    digest = local.sha256_json(definition)
    if (root / "definition.json").exists() and local.sha256_json(read(root / "definition.json")) != digest:
        raise ValueError("Runtime and audit have different fork definitions")
    for task in definition["tasks"]:
        path = path_for(root, task)
        expected.add(path)
        if not path.exists():
            missing.append(task["task_id"])
            continue
        try:
            record = read(path)
            validate(args, digest, task, parents[task["parent_task_id"]], record)
            valid.append({"id": task["task_id"], "path": str(path), "sha256": local.sha256_file(path)})
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            failed.append({"id": task["task_id"], "error": str(exc)})
    unexpected = sorted(str(p) for p in set((root / "tasks").rglob("*.json")) - expected)
    return {"native_validation": True, "scientific_complete": not (failed or missing or unexpected),
            "expected": len(expected), "valid": valid, "failed": failed, "missing": missing,
            "unexpected": unexpected, "definition_sha256": digest, "known_api_cost_usd": 0}


def main():
    parser = ArgumentParser()
    parser.add_argument("--family", choices=("arrivals", "withdrawals"), required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--campaign-tag", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--parent-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--job-id")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--fork-eligibility", choices=("focal-incorrect",), default="focal-incorrect")
    parser.add_argument("--collection-window", choices=("figure2",), default="figure2")
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("audit", "run", "preflight"):
        modes.add_argument("--" + mode, action="store_true")
    args = parser.parse_args()
    expected = mechanics.ARRIVAL_PATTERNS if args.family == "arrivals" else ("support-cycle", "sweep")
    if args.model != MODEL or args.campaign_tag != TAG or args.condition not in expected:
        raise ValueError("Unexpected V10 focal-window campaign")
    definition, parents = plan(args)
    root = args.output_root / MODEL
    if args.audit:
        print(json.dumps(audit(args, definition, parents, root)))
        return 0
    if root.exists():
        raise ValueError("Fresh fork result directory required")
    if args.preflight:
        print(json.dumps(definition))
        return 0
    proof = read(Path(os.environ["AMOS_PNAS_V10_FIGURE2_READY"]))
    serving = definition["serving"]
    if (proof != {"sha256": local.sha256_json(definition), "output": str(root)}
            or not args.job_id or args.job_id != os.environ["SLURM_JOB_ID"]
            or os.environ["AMOS_SERVING_PROFILE"] != serving["profile_id"]
            or int(os.environ["MAX_PARALLEL_GAMES"]) != serving["parallel_games"]
            or int(os.environ["MAX_NUM_SEQS"]) != serving["max_num_seqs"]
            or os.environ["AMOS_VLLM_EXECUTION_MODE"] != "compiled"):
        raise ValueError("Live fork runtime does not match the native CPU plan")
    return run(args, definition, parents, root)


if __name__ == "__main__":
    raise SystemExit(main())
