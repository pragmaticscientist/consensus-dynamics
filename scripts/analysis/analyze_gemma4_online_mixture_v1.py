"""Validate saved live Gemma mixtures and aggregate equal-support rewards."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import fcntl
import hashlib
import io
import json
from pathlib import Path
import statistics
from typing import Any

from consensus_dynamics import gemma_online_mixture as design
from consensus_dynamics.paths import REPOSITORY_ROOT
from consensus_dynamics.storage import temporary_sibling
from consensus_dynamics.validation import ValidationError, load_artifact
from scripts.experiments.robustness.run_gemma4_online_mixture_v1 import (
    RECOVERY_TAG, RECOVERY_TASK_IDS, atomic_json, fingerprint, game_path, partition_dir, task_by_id,
    registered_design, validate_game,
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gemma_scores(result: dict[str, Any]) -> dict[str, float]:
    indices = result["config"]["gemma_agent_indices"]
    rounds = result["rounds"]
    if not indices or len(rounds) != design.NUM_ROUNDS:
        raise ValueError("Gemma scores require G >= 1 and all 15 states")
    correct = result["correct_bit"]
    counts = [sum(row["votes"][index] == correct for index in indices) for row in rounds]
    return {
        "individual_score_percent": 100.0 * sum(counts) / (len(rounds) * len(indices)),
        "collective_score_percent": 100.0 * sum(count == len(indices) for count in counts) / len(rounds),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    temporary = temporary_sibling(path)
    try:
        temporary.write_text(buffer.getvalue(), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def aggregate_games(
    games: list[dict[str, Any]], objectives: tuple[str, ...], *,
    replicate_indices: tuple[int, ...] = (1, 2, 3, 4, 5),
):
    replicate_count = len(replicate_indices)
    expected_games = replicate_count * len(design.SUPPORTS)
    supports = []
    cells = []
    for objective in objectives:
        score_key = f"{objective}_score_percent"
        for cell in design.compositions():
            selected = [row for row in games if (
                row["objective"], row["k_r"], row["k_m"]
            ) == (objective, cell.k_r, cell.k_m)]
            support_rows = []
            for support in design.SUPPORTS:
                rows = [row for row in selected if row["initial_correct_support"] == support]
                valid = [row for row in rows if row["status"] == "valid"]
                row = {
                    "objective": objective, "k_r": cell.k_r, "k_m": cell.k_m,
                    "n_gemma": cell.n_gemma, "initial_correct_support": support,
                    "expected_games": replicate_count, "valid_games": len(valid),
                    "failed_games": sum(r["status"] in ("failed", "interrupted", "invalid") for r in rows),
                    "pending_games": sum(r["status"] == "pending" for r in rows),
                    "unattempted_games": sum(r["status"] == "unattempted" for r in rows),
                    "mean_gemma_score_percent": statistics.mean(r[score_key] for r in valid) if valid else "",
                    "score_stddev": statistics.stdev(r[score_key] for r in valid) if len(valid) > 1 else "",
                }
                supports.append(row)
                support_rows.append(row)
            coverage = sum(row["valid_games"] for row in support_rows)
            all_supports = all(row["valid_games"] > 0 for row in support_rows)
            mcse = ""
            if coverage == expected_games:
                replicate_means = [statistics.mean(
                    row[score_key] for row in selected if row["replicate"] == replicate
                ) for replicate in replicate_indices]
                mcse = statistics.stdev(replicate_means) / replicate_count ** 0.5
            cells.append({
                "objective": objective, "k_r": cell.k_r, "k_m": cell.k_m,
                "n_gemma": cell.n_gemma, "expected_games": expected_games, "valid_games": coverage,
                "failed_games": sum(row["failed_games"] for row in support_rows),
                "pending_games": sum(row["pending_games"] for row in support_rows),
                "unattempted_games": sum(row["unattempted_games"] for row in support_rows),
                "supports_represented": sum(row["valid_games"] > 0 for row in support_rows),
                "coverage": "complete" if coverage == expected_games else "partial" if all_supports else "missing_supports",
                "mean_gemma_score_percent": statistics.mean(row["mean_gemma_score_percent"] for row in support_rows) if all_supports else "",
                "mcse_percent": mcse,
            })
    return supports, cells


def analyze(
    raw_root: Path, results_dir: Path, *, make_plots: bool = True,
    recovery_root: Path | None = None,
) -> dict[str, Any]:
    definitions = [partition_dir(raw_root, i) / "definition.json" for i in range(2)]
    available = [path for path in definitions if path.is_file()]
    if not available:
        raise ValueError("no saved mixture campaign definitions")
    definition = load_artifact(available[0])
    design = registered_design(definition.get("campaign_design"))
    if recovery_root is not None and design.CAMPAIGN_DESIGN != "gemma4_online_policy_mixture_v1":
        raise ValueError("registered recovery applies only to the original seed batch")
    if make_plots and design.CAMPAIGN_DESIGN != "gemma4_online_policy_mixture_v1":
        raise ValueError("use --no-plot for the seed extension; the combined heatmap is a separate export")
    # Freeze the scientific/serving descriptor, including the seed prefix and partition map.
    if any(definition.get(key) != value for key, value in design.descriptor().items()):
        raise ValueError("saved mixture schedule differs from the registered design")
    if any(load_artifact(path) != definition for path in available):
        raise ValueError("job partitions have different campaign definitions")
    objectives = tuple(definition["objectives"])
    results_dir.mkdir(parents=True, exist_ok=True)
    with (raw_root / ".analysis.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        games = []
        inputs = [{"path": str(path.resolve()), "sha256": file_sha256(path)} for path in available]
        expected_paths = set()
        for shard in range(2):
            for task in design.tasks(objectives, shard):
                path = game_path(raw_root, shard, task)
                expected_paths.add(path)
                journal_path = path.with_name("attempt.json")
                row = {
                    **asdict(task), "task_id": task.task_id, "shard_index": shard,
                    "n_gemma": task.n_gemma, "status": "unattempted",
                    "individual_score_percent": "", "collective_score_percent": "",
                    "artifact_path": str(path.resolve()), "artifact_sha256": "", "error": "",
                }
                journal = load_artifact(journal_path) if journal_path.is_file() else None
                if journal is not None:
                    for key, value in asdict(task).items():
                        if journal.get(key) != value:
                            raise ValueError(f"task journal mismatch: {journal_path}")
                    row["status"] = "pending" if journal.get("status") == "in_progress" else "failed"
                    inputs.append({"path": str(journal_path.resolve()), "sha256": file_sha256(journal_path)})
                if path.is_file():
                    # Bind the exact bytes used for validation/scoring, even if another game is running.
                    content = path.read_bytes()
                    row["artifact_sha256"] = hashlib.sha256(content).hexdigest()
                    try:
                        result = json.loads(content)
                        # validate_game accepts an already-read snapshot to avoid races with round checkpoints.
                        validate_game(path, task, definition, result=result)
                    except (ValidationError, ValueError, KeyError, TypeError) as exc:
                        row["error"] = str(exc)
                        row["status"] = "pending" if journal and journal.get("status") == "in_progress" else "invalid"
                    else:
                        row.update(status="valid", **gemma_scores(result))
                    inputs.append({"path": row["artifact_path"], "sha256": row["artifact_sha256"], "status": row["status"]})
                games.append(row)
        unexpected = set(raw_root.glob("shard-*/games/**/game.json")) - expected_paths
        if unexpected:
            raise ValueError("unexpected or duplicate games outside the frozen schedule")
        recovery_inputs = []
        if recovery_root is not None:
            recovery_definitions = [partition_dir(recovery_root, shard) / "definition.json" for shard in range(2)]
            available_recovery_definitions = [path for path in recovery_definitions if path.is_file()]
            if not available_recovery_definitions:
                raise ValueError("recovery root has no saved campaign definitions")
            recovery_definition = load_artifact(available_recovery_definitions[0])
            if recovery_definition.get("campaign_tag") != RECOVERY_TAG:
                raise ValueError("unexpected recovery campaign tag")
            if any(load_artifact(path) != recovery_definition for path in available_recovery_definitions):
                raise ValueError("recovery partitions have different campaign definitions")
            for path in available_recovery_definitions:
                recovery_inputs.append({"path": str(path.resolve()), "sha256": file_sha256(path)})
            primary_definition = definition
            for key in ("campaign_tag", "campaign_id"):
                primary_definition = {**primary_definition}
                primary_definition.pop(key, None)
            comparable_recovery_definition = {**recovery_definition}
            for key in ("campaign_tag", "campaign_id"):
                comparable_recovery_definition.pop(key, None)
            if comparable_recovery_definition != primary_definition:
                raise ValueError("recovery campaign changed the frozen game or serving definition")
            rows_by_task = {row["task_id"]: row for row in games}
            recovery_expected_paths = set()
            for shard, task in (task_by_id(task_id) for task_id in RECOVERY_TASK_IDS):
                path = game_path(recovery_root, shard, task)
                recovery_expected_paths.add(path)
                journal_path = path.with_name("attempt.json")
                journal = load_artifact(journal_path) if journal_path.is_file() else None
                row = rows_by_task[task.task_id]
                recovery_status = "unattempted"
                recovery_error = ""
                if journal is not None:
                    recovery_status = "pending" if journal.get("status") == "in_progress" else str(journal.get("status", "failed"))
                    recovery_inputs.append({"path": str(journal_path.resolve()), "sha256": file_sha256(journal_path)})
                if path.is_file():
                    content = path.read_bytes()
                    recovery_sha256 = hashlib.sha256(content).hexdigest()
                    try:
                        result = json.loads(content)
                        validate_game(path, task, recovery_definition, result=result)
                    except (ValidationError, ValueError, KeyError, TypeError) as exc:
                        recovery_status = "pending" if journal and journal.get("status") == "in_progress" else "invalid"
                        recovery_error = str(exc)
                    else:
                        recovery_status = "valid"
                        if row["status"] == "valid":
                            raise ValueError(f"recovery would duplicate an already valid primary task: {task.task_id}")
                        row["primary_status"] = row["status"]
                        row["primary_artifact_path"] = row["artifact_path"]
                        row["primary_artifact_sha256"] = row["artifact_sha256"]
                        row.update(
                            status="valid", artifact_path=str(path.resolve()), artifact_sha256=recovery_sha256,
                            recovery_status="valid", recovery_artifact_path=str(path.resolve()),
                            recovery_artifact_sha256=recovery_sha256, recovery_campaign_tag=RECOVERY_TAG,
                            **gemma_scores(result),
                        )
                    recovery_inputs.append({
                        "path": str(path.resolve()), "sha256": recovery_sha256,
                        "status": recovery_status, "task_id": task.task_id,
                    })
                if recovery_status != "valid" or not path.is_file():
                    row["recovery_status"] = recovery_status
                    row["recovery_campaign_tag"] = RECOVERY_TAG
                    if recovery_error:
                        row["recovery_error"] = recovery_error
                else:
                    row["recovery_status"] = "valid"
            unexpected_recovery = set(recovery_root.glob("shard-*/games/**/game.json")) - recovery_expected_paths
            if unexpected_recovery:
                raise ValueError("unexpected games in failed-game recovery root")
            inputs.extend(recovery_inputs)
        replicate_indices = tuple(definition.get("replicate_indices", (1, 2, 3, 4, 5)))
        supports, cells = aggregate_games(games, objectives, replicate_indices=replicate_indices)
        write_csv(results_dir / "games.csv", games)
        write_csv(results_dir / "support-scores.csv", supports)
        write_csv(results_dir / "cell-scores.csv", cells)
        provenance = {
            "analysis_id": design.CAMPAIGN_DESIGN, "campaign_tag": definition["campaign_tag"],
            "campaign_definition_sha256": fingerprint(definition),
            "definition": definition, "raw_root": str(raw_root.resolve()), "inputs": inputs,
            "recovery_root": str(recovery_root.resolve()) if recovery_root is not None else None,
            "recovery_campaign_definition": recovery_definition if recovery_root is not None else None,
            "scoring": {
                "population": "uninformed Gemma agents only", "states": "R0--R14",
                "individual": "100 * sum(correct Gemma agents over states) / (15 * G)",
                "collective": "100 * number of states with all Gemma agents correct / 15",
                "aggregation": "mean of valid games within each support, then equal mean across all five supports",
                "mcse": "complete cells only: standard error across five replicate means, pairing supports within each baseline seed",
                "failures": "excluded from scores, counted explicitly; missing supports leave cell score unavailable",
                "replicate_indices": list(replicate_indices),
            },
            "coverage": {status: sum(row["status"] == status for row in games) for status in (
                "valid", "failed", "invalid", "interrupted", "pending", "unattempted"
            )},
            "sources": {
                str(path.relative_to(REPOSITORY_ROOT)): file_sha256(path)
                for path in (
                    REPOSITORY_ROOT / "consensus_dynamics/experiment.py",
                    REPOSITORY_ROOT / "consensus_dynamics/gemma_online_mixture.py",
                    REPOSITORY_ROOT / "consensus_dynamics/validation.py",
                    REPOSITORY_ROOT / "scripts/experiments/robustness/run_gemma4_online_mixture_v1.py",
                    Path(__file__),
                ) + ((REPOSITORY_ROOT / "consensus_dynamics/gemma_online_mixture_remaining_seeds.py",)
                     if design.CAMPAIGN_DESIGN != "gemma4_online_policy_mixture_v1" else ())
            },
            "outputs": {name: {"sha256": file_sha256(results_dir / name)} for name in (
                "games.csv", "support-scores.csv", "cell-scores.csv"
            )},
        }
        atomic_json(results_dir / "provenance.json", provenance)
        if make_plots:
            from scripts.plotting.plot_gemma4_online_mixture_v1 import plot
            for objective in objectives:
                suffix = "" if definition["campaign_tag"] == design.DEFAULT_TAG else f"-{definition['campaign_tag']}"
                pdf_path = REPOSITORY_ROOT / "figures" / f"gemma4-31b-online-policy-mixture-{objective}-v1{suffix}.pdf"
                plot(results_dir, pdf_path, objective=objective)
        return provenance


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--recovery-root", type=Path)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args(argv)
    output = args.results_dir or REPOSITORY_ROOT / "results" / design.CAMPAIGN_DESIGN / args.raw_root.name
    result = analyze(args.raw_root, output, make_plots=not args.no_plot, recovery_root=args.recovery_root)
    print(json.dumps({"results_dir": str(output), "coverage": result["coverage"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
