"""Reproduce the hash-pinned 18-model prompt-v2 comparison analysis.

This command is entirely offline.  It validates and scores saved game artifacts,
applies the manual pseudocode codebook to saved responses, runs only trusted
Python translations, and writes deterministic CSV/Markdown/JSON outputs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Sequence

from consensus_dynamics.paths import REPOSITORY_ROOT
from consensus_dynamics.open_weight_campaign import (
    OPEN_WEIGHT_COMPARISON_NUM_ROUNDS,
    OPEN_WEIGHT_COMPARISON_REPLICATES,
    OPEN_WEIGHT_COMPARISON_SEEDS,
    OPEN_WEIGHT_COMPARISON_SUPPORT_LEVELS,
)
from scripts.analysis.open_weight_comparison_50_review import (
    ACTION_SWITCH,
    AgentState,
    REVIEW_VERSION,
    STOCHASTIC_PROGRAMS,
    policy_action,
    review_decisions,
    transcription,
)


ANALYSIS_ID = "open-weight-v2-comparison-50-analysis-v1"
INCLUDED_MODELS = (
    "gemma2-27b", "gemma2-9b", "gemma3-27b", "gemma4-31b",
    "gpt-oss-120b", "gpt-oss-20b", "llama3.1-70b", "llama3.1-8b",
    "llama3.3-70b", "qwen2.5-32b", "qwen2.5-7b", "qwen3-8b",
    "qwen3-vl-32b", "qwen3-vl-8b", "qwen3.5-27b", "qwen3.6-27b",
    "qwen3.6-35b-a3b", "qwen3.8-27b",
)
EXCLUDED_MODELS = {
    "qwen3.5-4b": "Incomplete cohort after repeated output-compliance failures; exclusion was approved before reward analysis and is not based on observed reward performance.",
    "gemma4-e4b": "Incomplete cohort after repeated output-compliance failures; exclusion was approved before reward analysis and is not based on observed reward performance.",
}
OBJECTIVES = ("collective", "individual")
GAME_CAMPAIGN = (
    "open-weight-v2-comparison-50-fixed-horizon-v1-{objective}-objective-v2-"
    "sampling-model-recommended-prefix-cache"
)
PSEUDOCODE_BASE = "vllm-results/open-weight-v2-pseudocode-h100-v1"
PSEUDOCODE_REPLACEMENTS = {
    "gemma2-27b": "vllm-results/owpc-recover-gemma2-27b-20260923-r1/gemma2-27b",
    "gemma2-9b": "vllm-results/owpc-recover-gemma2-9b-20260923-r1/gemma2-9b",
}
GAME_FILE_RE = re.compile(
    r"^run-support-(?P<support>\d+)-rep-(?P<replicate>\d+)-seed-(?P<seed>\d+)-job-[^.]+\.json$"
)
STOCHASTIC_TRIALS = 512
SIMULATION_SUPPORTS = (1, 2, 3, 4, 5)
MANIFEST_NAME = "cohort-manifest.json"


class AnalysisError(RuntimeError):
    """Raised when pinned input or cohort invariants are violated."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AnalysisError(f"cannot read JSON {path}: {exc}") from exc


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def relative(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def validate_game_payload(
    payload: dict[str, Any], *, model: str, objective: str, support: int,
    replicate: int, seed: int,
) -> None:
    protocol = f"relative_feedback_stay_switch_{objective}_objective_v2_open_weight_comparison_50_v1"
    if payload.get("protocol") != protocol:
        raise AnalysisError(f"{model}/{objective}/{support}/{replicate}: protocol mismatch")
    if payload.get("seed") != seed:
        raise AnalysisError(f"{model}/{objective}/{support}/{replicate}: seed mismatch")
    config = payload.get("config", {})
    execution = config.get("execution_metadata", {})
    spec = execution.get("experiment_spec", {})
    if (
        config.get("num_agents") != 10
        or config.get("num_rounds") != OPEN_WEIGHT_COMPARISON_NUM_ROUNDS
        or config.get("initialization") != "exact_correct_support"
        or config.get("initial_correct_support") != support
        or config.get("source_action_policy") != "fixed_informed_source_stay"
        or config.get("prompt_version") != "v2"
        or config.get("protocol_variant") != "open_weight_comparison_50_v1"
        or execution.get("model_key") != model
        or execution.get("sampling", {}).get("mode") != "model_recommended"
        or spec.get("objective") != objective
    ):
        raise AnalysisError(f"{model}/{objective}/{support}/{replicate}: configuration mismatch")
    rounds = payload.get("rounds")
    if not isinstance(rounds, list) or [row.get("round") for row in rounds] != list(range(15)):
        raise AnalysisError(f"{model}/{objective}/{support}/{replicate}: expected exact R0-R14")
    source = payload.get("source_index")
    correct = payload.get("correct_bit")
    if source not in range(10) or correct not in {0, 1}:
        raise AnalysisError(f"{model}/{objective}/{support}/{replicate}: invalid source/correct bit")
    for row in rounds:
        votes = row.get("votes")
        if not isinstance(votes, list) or len(votes) != 10 or set(votes) - {0, 1}:
            raise AnalysisError(f"{model}/{objective}/{support}/{replicate}: invalid votes")
        if votes[source] != correct:
            raise AnalysisError(f"{model}/{objective}/{support}/{replicate}: source changed")
        if row.get("correct_support") != sum(vote == correct for vote in votes):
            raise AnalysisError(f"{model}/{objective}/{support}/{replicate}: support mismatch")
    summary = payload.get("summary", {})
    if summary.get("rounds_completed") != 15 or summary.get("model_decision_rounds_completed") != 14:
        raise AnalysisError(f"{model}/{objective}/{support}/{replicate}: incomplete game")


def _game_records(repo_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    expected = {
        (support, replicate, seed)
        for support in OPEN_WEIGHT_COMPARISON_SUPPORT_LEVELS
        for replicate, seed in enumerate(OPEN_WEIGHT_COMPARISON_SEEDS, 1)
    }
    for objective in OBJECTIVES:
        campaign = GAME_CAMPAIGN.format(objective=objective)
        for model in INCLUDED_MODELS:
            model_dir = repo_root / "vllm-results" / campaign / model
            found: dict[tuple[int, int, int], list[Path]] = defaultdict(list)
            if not model_dir.is_dir():
                raise AnalysisError(f"missing game directory: {model_dir}")
            for path in sorted(model_dir.glob("run-support-*.json")):
                match = GAME_FILE_RE.match(path.name)
                if match:
                    key = tuple(int(match.group(name)) for name in ("support", "replicate", "seed"))
                    if key in expected:
                        found[key].append(path)
            missing = expected - set(found)
            if missing or set(found) - expected:
                raise AnalysisError(f"{model}/{objective}: missing={sorted(missing)}")
            for support, replicate, seed in sorted(expected):
                valid: list[tuple[str, Path, dict[str, Any]]] = []
                for candidate in found[(support, replicate, seed)]:
                    payload = load_json(candidate)
                    try:
                        validate_game_payload(
                            payload, model=model, objective=objective, support=support,
                            replicate=replicate, seed=seed,
                        )
                    except AnalysisError:
                        continue
                    started_at = payload.get("started_at")
                    if not isinstance(started_at, str):
                        raise AnalysisError(f"{candidate}: valid artifact lacks started_at")
                    valid.append((started_at, candidate, payload))
                if not valid:
                    raise AnalysisError(
                        f"{model}/{objective}/{support}/{replicate}: no valid completion"
                    )
                valid.sort(key=lambda item: (item[0], item[1].name))
                if len(valid) > 1 and valid[-1][0] == valid[-2][0]:
                    raise AnalysisError(
                        f"{model}/{objective}/{support}/{replicate}: duplicate latest completion"
                    )
                _, path, payload = valid[-1]
                records.append({
                    "task_id": f"{model}/{objective}/support-{support:02d}/replicate-{replicate:02d}",
                    "model": model, "objective": objective, "support": support,
                    "replicate": replicate, "seed": seed, "path": relative(path, repo_root),
                    "sha256": sha256_file(path),
                })
    if len(records) != 1800:
        raise AnalysisError(f"found {len(records)} rather than 1800 games")
    return records


def pseudocode_root(repo_root: Path, model: str) -> Path:
    return repo_root / PSEUDOCODE_REPLACEMENTS.get(model, f"{PSEUDOCODE_BASE}/{model}")


def _pseudocode_records(repo_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    records: list[dict[str, Any]] = []
    collections: list[dict[str, str]] = []
    for model in INCLUDED_MODELS:
        root = pseudocode_root(repo_root, model)
        inventory_path = root / "inventory.json"
        collection_manifest_path = root / "manifest.json"
        inventory = load_json(inventory_path)
        rows = inventory.get("rows", [])
        expected_ids = {
            f"{model}/{objective}/attempt-{attempt:02d}"
            for objective in OBJECTIVES for attempt in range(1, 11)
        }
        actual_ids = [row.get("task_id") for row in rows]
        if len(rows) != 20 or set(actual_ids) != expected_ids or len(set(actual_ids)) != 20:
            raise AnalysisError(f"{model}: pseudocode inventory is missing or duplicated")
        collections.append({
            "model": model, "root": relative(root, repo_root),
            "inventory_path": relative(inventory_path, repo_root),
            "inventory_sha256": sha256_file(inventory_path),
            "manifest_path": relative(collection_manifest_path, repo_root),
            "manifest_sha256": sha256_file(collection_manifest_path),
        })
        for row in sorted(rows, key=lambda item: item["task_id"]):
            path = root / row["artifact"]
            digest = sha256_file(path)
            if digest != row.get("artifact_sha256"):
                raise AnalysisError(f"{row['task_id']}: inventory artifact hash mismatch")
            payload = load_json(path)
            response = payload.get("response", {})
            status = row.get("status")
            if status not in {"completed", "truncated"} or response.get("status") != status:
                raise AnalysisError(f"{row['task_id']}: status mismatch")
            text = response.get("text")
            if status == "completed" and not isinstance(text, str):
                raise AnalysisError(f"{row['task_id']}: completed response has no text")
            records.append({
                "task_id": row["task_id"], "model": model,
                "objective": row["objective"], "attempt": row["attempt"],
                "status": status, "path": relative(path, repo_root), "sha256": digest,
                "text_sha256": sha256_text(text) if isinstance(text, str) else "",
            })
    counts = Counter(record["status"] for record in records)
    if len(records) != 360 or counts != {"completed": 356, "truncated": 4}:
        raise AnalysisError(f"unexpected pseudocode inventory: total={len(records)} counts={counts}")
    return records, collections


def initialize_manifest(repo_root: Path, path: Path) -> dict[str, Any]:
    """Create the one-time hash pin from the owner-approved source cohort."""

    if path.exists():
        raise AnalysisError(f"refusing to overwrite existing manifest: {path}")
    games = _game_records(repo_root)
    pseudocodes, collections = _pseudocode_records(repo_root)
    manifest = {
        "analysis_id": ANALYSIS_ID,
        "review_version": REVIEW_VERSION,
        "included_models": list(INCLUDED_MODELS),
        "excluded_models": [
            {"model": model, "reason": reason} for model, reason in EXCLUDED_MODELS.items()
        ],
        "objectives": list(OBJECTIVES),
        "counts": {"models": 18, "games": 1800, "games_per_model_objective": 50,
                   "pseudocode_scheduled": 360, "pseudocode_completed": 356,
                   "pseudocode_truncated": 4},
        "game_inputs": games,
        "pseudocode_collections": collections,
        "pseudocode_inputs": pseudocodes,
        "owner_decision": (
            "qwen3.5-4b and gemma4-e4b are analysis exclusions caused by incomplete, "
            "repeated output-compliance failures, not by observed reward performance. "
            "Raw artifacts and the 20-model serving registry remain unchanged."
        ),
        "duplicate_completion_selection": (
            "When retained retries contain more than one structurally valid completion for "
            "the same scheduled cell, select the completion with the latest recorded "
            "started_at value. Failed/partial and superseded artifacts remain in place."
        ),
    }
    write_json(path, manifest)
    return manifest


def validate_manifest(repo_root: Path, manifest: dict[str, Any]) -> None:
    if manifest.get("analysis_id") != ANALYSIS_ID:
        raise AnalysisError("analysis id mismatch")
    if tuple(manifest.get("included_models", ())) != INCLUDED_MODELS:
        raise AnalysisError("cohort model roster changed")
    if {row["model"] for row in manifest.get("excluded_models", [])} != set(EXCLUDED_MODELS):
        raise AnalysisError("model exclusions changed")
    game_records = manifest.get("game_inputs", [])
    pseudo_records = manifest.get("pseudocode_inputs", [])
    if len(game_records) != 1800 or len(pseudo_records) != 360:
        raise AnalysisError("manifest count mismatch")
    if len({row["task_id"] for row in game_records}) != 1800:
        raise AnalysisError("duplicate game task in manifest")
    if len({row["task_id"] for row in pseudo_records}) != 360:
        raise AnalysisError("duplicate pseudocode task in manifest")
    verify_pinned_files(repo_root, game_records + pseudo_records)

    # Re-scan before checking pins: this detects missing or duplicate task files,
    # not only a changed selected path.
    current_games = _game_records(repo_root)
    current_pseudocodes, current_collections = _pseudocode_records(repo_root)
    if current_games != game_records:
        raise AnalysisError("current game inventory differs from the pinned manifest")
    if current_pseudocodes != pseudo_records:
        raise AnalysisError("current pseudocode inventory differs from the pinned manifest")
    if current_collections != manifest.get("pseudocode_collections"):
        raise AnalysisError("current pseudocode collection metadata differs from the pin")


def verify_pinned_files(repo_root: Path, records: Sequence[dict[str, Any]]) -> None:
    """Detect missing, duplicate, unsafe, or content-changed pinned artifacts."""

    task_ids = [record.get("task_id") for record in records]
    if len(task_ids) != len(set(task_ids)):
        raise AnalysisError("duplicate task id in pinned records")
    for record in records:
        relative_path = Path(record["path"])
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise AnalysisError(f"unsafe pinned path for {record['task_id']}")
        path = repo_root / relative_path
        if not path.is_file():
            raise AnalysisError(f"missing pinned artifact for {record['task_id']}: {path}")
        if sha256_file(path) != record.get("sha256"):
            raise AnalysisError(f"changed pinned artifact for {record['task_id']}: {path}")


def score_states(
    states: Sequence[Sequence[bool]], *, source_index: int = 0
) -> tuple[float, float]:
    """Return R0–R14 individual and collective percentage rewards."""

    if len(states) != 15:
        raise ValueError("reward scoring requires exactly 15 states (R0-R14)")
    if source_index not in range(10):
        raise ValueError("invalid source index")
    uninformed_correct = 0
    collective_correct = 0
    for state in states:
        if len(state) != 10:
            raise ValueError("each state must contain ten participants")
        uninformed_correct += sum(bool(value) for index, value in enumerate(state) if index != source_index)
        collective_correct += int(all(state))
    return 100.0 * uninformed_correct / (9 * 15), 100.0 * collective_correct / 15


def descriptive(values: Sequence[float]) -> dict[str, float | int | None]:
    """Return count, mean, sample SD, and population SD."""

    if not values:
        return {"n": 0, "mean": None, "sample_sd": None, "population_sd": None}
    return {
        "n": len(values), "mean": statistics.fmean(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
        "population_sd": statistics.pstdev(values),
    }


def starting_configuration(initial_correct_support: int) -> str:
    """Label a ten-agent state as correct-support minus incorrect-support."""

    if not 1 <= initial_correct_support <= 9:
        raise ValueError("initial_correct_support must be between 1 and 9")
    return f"{initial_correct_support}-{10 - initial_correct_support}"


def score_game(path: Path) -> tuple[float, float]:
    individual, collective, _, _ = score_game_with_terminal_outcome(path)
    return individual, collective


def score_game_with_terminal_outcome(
    path: Path,
) -> tuple[float, float, int, str]:
    """Score R0–R14 and classify the final state by informed-correct support."""

    payload = load_json(path)
    correct = payload["correct_bit"]
    rounds = payload["rounds"]
    states = [[vote == correct for vote in row["votes"]] for row in rounds]
    individual, collective = score_states(states, source_index=payload["source_index"])
    final_correct_support = sum(states[-1])
    if final_correct_support == 10:
        outcome = "all_correct_10_0"
    elif final_correct_support == 1:
        outcome = "uninformed_wrong_consensus"
    else:
        outcome = "uninformed_split"
    return individual, collective, final_correct_support, outcome


def _trial_seed(
    artifact_sha256: str, program_id: str, support: int, trial: int,
    review_version: str = REVIEW_VERSION,
) -> int:
    material = f"{review_version}|{artifact_sha256}|{program_id}|{support}|{trial}"
    return int.from_bytes(hashlib.sha256(material.encode("ascii")).digest()[:8], "big")


def rollout_states(
    program_id: str, *, support: int, rng: random.Random | None,
    action_fn: Callable[[str, dict[str, int], random.Random | None, AgentState], str] = policy_action,
) -> list[list[bool]]:
    """Run one 15-state synchronous trajectory with a fixed correct source."""

    if support not in SIMULATION_SUPPORTS:
        raise ValueError("support must be in 1..5")
    agents = [AgentState(True, True)]
    agents.extend(
        AgentState(index < support, index < support)
        for index in range(1, 10)
    )
    states: list[list[bool]] = []
    for state_round in range(15):
        states.append([agent.current_correct for agent in agents])
        if state_round == 14:
            break
        prior = [agent.current_correct for agent in agents]
        actions: list[str] = []
        for index in range(1, 10):
            agree = sum(prior[other] == prior[index] for other in range(10) if other != index)
            memory = {"round": state_round + 1, "agree": agree, "disagree": 9 - agree}
            actions.append(action_fn(program_id, memory, rng, agents[index]))
        next_state = [True]
        next_state.extend(
            (not prior[index]) if actions[index - 1] == ACTION_SWITCH else prior[index]
            for index in range(1, 10)
        )
        for agent, value in zip(agents, next_state):
            agent.current_correct = value
        if not agents[0].current_correct:
            raise AssertionError("trusted rollout changed the source")
    return states


def rollout(
    program_id: str, *, support: int, rng: random.Random | None,
    action_fn: Callable[[str, dict[str, int], random.Random | None, AgentState], str] = policy_action,
) -> tuple[float, float]:
    """Run and score one trusted translated-policy rollout."""

    return score_states(rollout_states(program_id, support=support, rng=rng, action_fn=action_fn))


def simulate_response_by_support(
    program_id: str, artifact_sha256: str, *,
    action_fn: Callable[[str, dict[str, int], random.Random | None, AgentState], str] = policy_action,
    stochastic_programs: Collection[str] = STOCHASTIC_PROGRAMS,
    review_version: str = REVIEW_VERSION,
) -> dict[int, tuple[float, float]]:
    """Return one translated-policy reward pair for each initial support."""

    stochastic = program_id in stochastic_programs
    support_results: dict[int, tuple[float, float]] = {}
    for support in SIMULATION_SUPPORTS:
        trials = STOCHASTIC_TRIALS if stochastic else 1
        rows = []
        for trial in range(trials):
            rng = random.Random(
                _trial_seed(artifact_sha256, program_id, support, trial, review_version)
            ) if stochastic else None
            rows.append(rollout(program_id, support=support, rng=rng, action_fn=action_fn))
        support_results[support] = (
            statistics.fmean(row[0] for row in rows),
            statistics.fmean(row[1] for row in rows),
        )
    return support_results


def simulate_response(program_id: str, artifact_sha256: str) -> tuple[float, float]:
    support_results = simulate_response_by_support(program_id, artifact_sha256)
    return (
        statistics.fmean(row[0] for row in support_results.values()),
        statistics.fmean(row[1] for row in support_results.values()),
    )


def _response_support_reward_columns(
    analysis: str,
    support_results: dict[int, tuple[float, float]] | None,
) -> dict[str, float | None]:
    """Keep each trusted response's support-specific scores for later filtering."""

    columns: dict[str, float | None] = {}
    for support in SIMULATION_SUPPORTS:
        reward_pair = None if support_results is None else support_results[support]
        columns[f"{analysis}_individual_reward_support_{support}"] = (
            None if reward_pair is None else reward_pair[0]
        )
        columns[f"{analysis}_collective_reward_support_{support}"] = (
            None if reward_pair is None else reward_pair[1]
        )
    return columns


def _format_number(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.10f}".rstrip("0").rstrip(".")
    return str(value)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _format_number(row.get(field)) for field in fields})


def _stats_columns(prefix: str, individual: Sequence[float], collective: Sequence[float]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for reward, values in (("individual", individual), ("collective", collective)):
        stats = descriptive(values)
        for name, value in stats.items():
            result[f"{prefix}_{reward}_{name}"] = value
    return result


def _pseudocode_support_summary_rows(
    scores: dict[tuple[str, str, str, int], list[tuple[float, float]]]
) -> list[dict[str, Any]]:
    """Summarize translated responses by model, objective, and support."""

    rows: list[dict[str, Any]] = []
    for model in INCLUDED_MODELS:
        for objective in OBJECTIVES:
            for support in SIMULATION_SUPPORTS:
                row: dict[str, Any] = {
                    "model": model,
                    "elicitation_objective": objective,
                    "initial_correct_support": support,
                    "initial_incorrect_support": 10 - support,
                    "starting_configuration": starting_configuration(support),
                }
                for analysis_name in ("strict", "sensitivity"):
                    values = scores.get((model, objective, analysis_name, support), [])
                    row.update(_stats_columns(
                        f"pseudocode_{analysis_name}",
                        [value[0] for value in values],
                        [value[1] for value in values],
                    ))
                rows.append(row)
    return rows


def analyze(repo_root: Path, manifest: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    validate_manifest(repo_root, manifest)
    reviews = review_decisions()
    pseudo_by_task = {row["task_id"]: row for row in manifest["pseudocode_inputs"]}
    if set(reviews) != set(pseudo_by_task):
        raise AnalysisError("manual review and pseudocode manifest task sets differ")

    game_scores: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    online_game_rows: list[dict[str, Any]] = []
    for record in sorted(manifest["game_inputs"], key=lambda item: item["task_id"]):
        (
            individual_reward,
            collective_reward,
            final_correct_support,
            final_outcome,
        ) = score_game_with_terminal_outcome(repo_root / record["path"])
        game_scores[(record["model"], record["objective"])].append(
            (individual_reward, collective_reward)
        )
        support = record["support"]
        online_game_rows.append({
            "task_id": record["task_id"],
            "model": record["model"],
            "objective": record["objective"],
            "initial_correct_support": support,
            "initial_incorrect_support": 10 - support,
            "starting_configuration": starting_configuration(support),
            "final_correct_support": final_correct_support,
            "final_outcome": final_outcome,
            "replicate": record["replicate"],
            "seed": record["seed"],
            "artifact_path": record["path"],
            "artifact_sha256": record["sha256"],
            "individual_reward": individual_reward,
            "collective_reward": collective_reward,
        })
    if len(online_game_rows) != 1800:
        raise AnalysisError(f"expected 1800 online game rows, got {len(online_game_rows)}")

    review_rows: list[dict[str, Any]] = []
    pseudo_scores: dict[tuple[str, str, str], list[tuple[float, float]]] = defaultdict(list)
    pseudo_support_scores: dict[
        tuple[str, str, str, int], list[tuple[float, float]]
    ] = defaultdict(list)
    for task_id in sorted(pseudo_by_task):
        record = pseudo_by_task[task_id]
        decision = reviews[task_id]
        if record["status"] == "truncated" and decision.status != "truncated":
            raise AnalysisError(f"{task_id}: codebook/inventory truncation mismatch")
        if record["status"] == "completed" and decision.status == "truncated":
            raise AnalysisError(f"{task_id}: completed response marked truncated")
        scores: dict[str, tuple[float, float] | None] = {}
        support_scores_by_analysis: dict[
            str, dict[int, tuple[float, float]] | None
        ] = {}
        for analysis_name, program in (
            ("strict", decision.strict_program), ("sensitivity", decision.sensitivity_program)
        ):
            support_results = (
                None if program is None
                else simulate_response_by_support(program, record["sha256"])
            )
            support_scores_by_analysis[analysis_name] = support_results
            scores[analysis_name] = (
                None if support_results is None else (
                    statistics.fmean(value[0] for value in support_results.values()),
                    statistics.fmean(value[1] for value in support_results.values()),
                )
            )
            if scores[analysis_name] is not None:
                pseudo_scores[(record["model"], record["objective"], analysis_name)].append(scores[analysis_name])
                assert support_results is not None
                for support, reward_pair in support_results.items():
                    pseudo_support_scores[(
                        record["model"], record["objective"], analysis_name, support
                    )].append(reward_pair)
        review_row = {
            **record,
            "strict_translation_status": "translated" if decision.strict_program else "not_translated",
            "strict_program_id": decision.strict_program or "",
            "sensitivity_translation_status": "translated" if decision.sensitivity_program else "not_translated",
            "sensitivity_program_id": decision.sensitivity_program or "",
            "review_status": decision.status,
            "transcription": transcription(decision.sensitivity_program or decision.strict_program),
            "assumption": decision.assumption,
            "exclusion_rationale": "" if decision.sensitivity_program else decision.rationale,
            "review_rationale": decision.rationale,
            "strict_individual_reward": None if scores["strict"] is None else scores["strict"][0],
            "strict_collective_reward": None if scores["strict"] is None else scores["strict"][1],
            "sensitivity_individual_reward": None if scores["sensitivity"] is None else scores["sensitivity"][0],
            "sensitivity_collective_reward": None if scores["sensitivity"] is None else scores["sensitivity"][1],
        }
        for analysis_name, program in (
            ("strict", decision.strict_program),
            ("sensitivity", decision.sensitivity_program),
        ):
            review_row.update(
                _response_support_reward_columns(
                    analysis_name, support_scores_by_analysis[analysis_name]
                )
            )
        review_rows.append(review_row)

    summary_rows: list[dict[str, Any]] = []
    for model in INCLUDED_MODELS:
        for objective in OBJECTIVES:
            games = game_scores[(model, objective)]
            if len(games) != 50:
                raise AnalysisError(f"{model}/{objective}: expected 50 game scores")
            selected_reviews = [
                row for row in review_rows if row["model"] == model and row["objective"] == objective
            ]
            row: dict[str, Any] = {
                "model": model, "elicitation_objective": objective,
                "game_n": 50, "pseudocode_scheduled_n": 10,
                "pseudocode_completed_n": sum(item["status"] == "completed" for item in selected_reviews),
                "pseudocode_truncated_n": sum(item["status"] == "truncated" for item in selected_reviews),
                "pseudocode_nontranslatable_strict_n": sum(item["strict_program_id"] == "" for item in selected_reviews),
                "pseudocode_nontranslatable_sensitivity_n": sum(item["sensitivity_program_id"] == "" for item in selected_reviews),
            }
            row.update(_stats_columns("game", [value[0] for value in games], [value[1] for value in games]))
            for analysis_name in ("strict", "sensitivity"):
                values = pseudo_scores[(model, objective, analysis_name)]
                row.update(_stats_columns(
                    f"pseudocode_{analysis_name}",
                    [value[0] for value in values], [value[1] for value in values],
                ))
            summary_rows.append(row)

    summary_fields = list(summary_rows[0])
    review_fields = list(review_rows[0])
    pseudocode_support_rows = _pseudocode_support_summary_rows(pseudo_support_scores)
    online_game_fields = [
        "task_id", "model", "objective", "initial_correct_support",
        "initial_incorrect_support", "starting_configuration", "final_correct_support",
        "final_outcome", "replicate", "seed", "artifact_path", "artifact_sha256",
        "individual_reward", "collective_reward",
    ]
    pseudocode_support_fields = list(pseudocode_support_rows[0])
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "model-objective-reward-summary.csv"
    review_path = output_dir / "pseudocode-review.csv"
    online_games_path = output_dir / "online-game-rewards.csv"
    pseudocode_support_path = output_dir / "pseudocode-support-reward-summary.csv"
    report_path = output_dir / "REPORT.md"
    provenance_path = output_dir / "provenance.json"
    write_csv(summary_path, summary_rows, summary_fields)
    write_csv(review_path, review_rows, review_fields)
    write_csv(online_games_path, online_game_rows, online_game_fields)
    write_csv(pseudocode_support_path, pseudocode_support_rows, pseudocode_support_fields)

    report_lines = [
        "# Prompt-v2 18-model open-weight analysis", "",
        "This report analyzes the owner-approved 18-model cohort. `qwen3.5-4b` and "
        "`gemma4-e4b` are excluded because repeated output-compliance failures left their "
        "cohorts incomplete; the decision was made independently of reward performance. "
        "Their raw data and the 20-model serving registry remain unchanged.", "",
        "Live rewards use all 15 states R0–R14. Individual reward is the percentage of "
        "correct uninformed agent-states (source excluded); collective reward is the "
        "percentage of states with all ten correct. Pseudocode simulations use supports "
        "1–5 equally, 14 synchronous decisions, a fixed correct source, one exact rollout "
        "for deterministic policies, and 512 fixed-seed trials/support for explicit "
        "stochastic policies. The game artifacts use exact initial correct support 1–5 "
        "(correct/incorrect configurations 1–9 through 5–5).", "",
        "`online-game-rewards.csv` contains one row per validated game, including the "
        "artifact path and SHA-256, both rewards, and the R14 terminal outcome. The "
        "terminal outcome is `uninformed_split` for final correct support 2–9, "
        "`uninformed_wrong_consensus` for support 1, and `all_correct_10_0` for support 10. "
        "`pseudocode-support-reward-summary.csv` contains "
        "strict and sensitivity reward summaries for each model, objective, and support. "
        "`pseudocode-review.csv` also retains each translated response's reward at each "
        "support, so filtered-support plots can average supports within response before "
        "summarizing responses. "
        "Both files retain all five configurations; omit 5–5 only when producing plots.",
        "", "## Translation inventory", "",
        "| Model | Objective | Completed | Truncated | Strict translated | Sensitivity translated | Non-translation reasons |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for model in INCLUDED_MODELS:
        for objective in OBJECTIVES:
            rows = [row for row in review_rows if row["model"] == model and row["objective"] == objective]
            reasons = Counter(row["review_status"] for row in rows if row["strict_program_id"] == "")
            reason_text = ", ".join(f"{name}: {count}" for name, count in sorted(reasons.items())) or "none"
            report_lines.append(
                f"| {model} | {objective} | {sum(r['status'] == 'completed' for r in rows)} | "
                f"{sum(r['status'] == 'truncated' for r in rows)} | "
                f"{sum(bool(r['strict_program_id']) for r in rows)} | "
                f"{sum(bool(r['sensitivity_program_id']) for r in rows)} | {reason_text} |"
            )
    report_lines.extend([
        "", "## Interpretation", "",
        "Strict results include only complete, unique, protocol-compatible rules. The "
        "sensitivity analysis adds only the predeclared minimal completions recorded in "
        "`pseudocode-review.csv`. Missing and non-translatable responses are not imputed. "
        "Means and both sample (`N-1`) and population (`N`) SDs are reported in the summary CSVs.", "",
        "Reproduce from the repository root with:", "",
        "```bash", "python -m scripts.analysis.analyze_open_weight_comparison_50", "```", "",
    ])
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    provenance = {
        "analysis_id": ANALYSIS_ID,
        "cohort_manifest": relative((output_dir / MANIFEST_NAME), repo_root)
        if (output_dir / MANIFEST_NAME).exists() else relative(Path(manifest["_manifest_path"]), repo_root),
        "cohort_manifest_sha256": sha256_file(Path(manifest["_manifest_path"])),
        "review_version": REVIEW_VERSION,
        "counts": manifest["counts"],
        "reward_definitions": {
            "scale": "percentage (0-100)", "states": "R0-R14 inclusive",
            "individual": "correct uninformed participant-states / (9 * 15); fixed source excluded",
            "collective": "states in which all ten participants are correct / 15",
            "standard_deviations": {"sample": "N-1", "population": "N"},
        },
        "terminal_outcome_definitions": {
            "timepoint": "R14",
            "uninformed_split": "final correct support 2-9; the nine uninformed participants are not unanimous",
            "uninformed_wrong_consensus": "final correct support 1; all nine uninformed participants are wrong",
            "all_correct_10_0": "final correct support 10; all ten participants are correct",
        },
        "simulation": {
            "supports": list(SIMULATION_SUPPORTS), "support_weighting": "equal",
            "support_label_order": "initial_correct_support-initial_incorrect_support",
            "states": 15, "decision_rounds": 14, "synchronous": True,
            "early_stopping": False, "consensus_carry_forward": False,
            "source": "index 0, fixed correct", "deterministic_trials_per_support": 1,
            "stochastic_trials_per_support": STOCHASTIC_TRIALS,
            "seed_derivation": "first 64 bits of SHA-256(review version|artifact sha|program|support|trial)",
            "missing_translation_policy": "available-case; no imputation",
            "generated_text_execution": False,
        },
        "inputs": {
            "game_artifact_count": 1800, "pseudocode_artifact_count": 360,
            "online_game_row_count": len(online_game_rows),
            "pseudocode_support_summary_row_count": len(pseudocode_support_rows),
            "pseudocode_collection_files": manifest["pseudocode_collections"],
        },
        "implementation": [
            {
                "path": relative(repo_root / "scripts/analysis/analyze_open_weight_comparison_50.py", repo_root),
                "sha256": sha256_file(repo_root / "scripts/analysis/analyze_open_weight_comparison_50.py"),
            },
            {
                "path": relative(repo_root / "scripts/analysis/open_weight_comparison_50_review.py", repo_root),
                "sha256": sha256_file(repo_root / "scripts/analysis/open_weight_comparison_50_review.py"),
            },
        ],
        "outputs": {
            path.name: sha256_file(path) for path in (
                summary_path, review_path, online_games_path,
                pseudocode_support_path, report_path,
            )
        },
    }
    write_json(provenance_path, provenance)
    return {
        "summary": summary_path,
        "review": review_path,
        "online_games": online_games_path,
        "pseudocode_support": pseudocode_support_path,
        "report": report_path,
        "provenance": provenance_path,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_dir = REPOSITORY_ROOT / "results" / ANALYSIS_ID
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPOSITORY_ROOT)
    parser.add_argument("--manifest", type=Path, default=default_dir / MANIFEST_NAME)
    parser.add_argument("--output-dir", type=Path, default=default_dir)
    parser.add_argument(
        "--initialize-manifest", action="store_true",
        help="one-time maintainer operation: create the hash pin; refuses overwrite",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    manifest_path = args.manifest.resolve()
    if args.initialize_manifest:
        initialize_manifest(repo_root, manifest_path)
        print(f"initialized {manifest_path}")
        return 0
    manifest = load_json(manifest_path)
    manifest["_manifest_path"] = str(manifest_path)
    outputs = analyze(repo_root, manifest, args.output_dir.resolve())
    for name, path in outputs.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
