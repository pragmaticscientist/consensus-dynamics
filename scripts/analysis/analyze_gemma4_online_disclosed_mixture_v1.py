"""Validate informed Gemma mixture games and pair them with the V2 baseline."""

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

from consensus_dynamics import gemma_online_disclosed_mixture as design
from consensus_dynamics import gemma_online_mixture as baseline_design
from consensus_dynamics.paths import REPOSITORY_ROOT
from consensus_dynamics.storage import temporary_sibling
from consensus_dynamics.validation import ValidationError, load_artifact
from scripts.analysis.analyze_gemma4_online_mixture_v1 import gemma_scores
from scripts.experiments.robustness import run_gemma4_online_disclosed_mixture_v1 as runner
from scripts.experiments.robustness import run_gemma4_online_mixture_v1 as baseline_runner


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def _baseline_task(task: design.Task) -> baseline_design.Task:
    k_r = task.k if task.role == "random" else 0
    k_m = task.k if task.role == "majority" else 0
    return baseline_design.Task(
        task.objective, k_r, k_m, task.initial_correct_support, task.replicate, task.seed
    )


def _load_definitions(root: Path, *, expected_design: str) -> tuple[dict[str, Any], list[Path]]:
    paths = [runner.partition_dir(root, i) / "definition.json" for i in range(2)]
    available = [path for path in paths if path.is_file()]
    if not available:
        raise ValueError(f"no saved {expected_design} campaign definition under {root}")
    definition = load_artifact(available[0])
    if definition.get("campaign_design") != expected_design:
        raise ValueError(f"unexpected campaign design under {root}")
    if any(load_artifact(path) != definition for path in available):
        raise ValueError("job partitions have different campaign definitions")
    return definition, available


def _read_game(path: Path, task: Any, definition: dict[str, Any], validator) -> tuple[dict[str, Any] | None, str, str]:
    if not path.is_file():
        return None, "unattempted", ""
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    try:
        result = json.loads(content)
        validator(path, task, definition, result=result)
    except (ValidationError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        return None, "invalid", str(exc)
    return result, "valid", digest


def _baseline_game(
    raw_root: Path,
    task: baseline_design.Task,
    definition: dict[str, Any],
    recovery_root: Path | None,
    recovery_definition: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, str, str, str]:
    primary_match = None
    primary_path = None
    primary_status = "unattempted"
    primary_hash = ""
    for shard in range(baseline_design.SHARD_COUNT):
        candidate = baseline_runner.game_path(raw_root, shard, task)
        if candidate.exists() or candidate.with_name("attempt.json").exists():
            primary_path = candidate
            break
    if primary_path is not None:
        primary_match, primary_status, primary_hash = _read_game(
            primary_path, task, definition, baseline_runner.validate_game
        )
        journal = primary_path.with_name("attempt.json")
        if primary_status == "unattempted" and journal.is_file():
            primary_status = "failed"
    recovery_match = None
    recovery_path = None
    recovery_hash = ""
    if recovery_root is not None and recovery_definition is not None:
        try:
            shard, recovery_task = baseline_runner.task_by_id(task.task_id)
        except ValueError:
            shard, recovery_task = -1, None
        if recovery_task is not None:
            recovery_path = baseline_runner.game_path(recovery_root, shard, recovery_task)
            if recovery_path.exists():
                recovery_match, recovery_status, recovery_hash = _read_game(
                    recovery_path, recovery_task, recovery_definition,
                    baseline_runner.validate_game,
                )
                if recovery_match is not None and primary_match is not None:
                    raise ValueError(f"duplicate valid baseline games for {task.task_id}")
    if recovery_match is not None:
        return recovery_match, "valid", str(recovery_path.resolve()), recovery_hash
    if primary_match is not None:
        return primary_match, "valid", str(primary_path.resolve()), primary_hash
    if primary_path is not None:
        return None, primary_status, str(primary_path.resolve()), primary_hash
    if recovery_path is not None and recovery_path.exists():
        return None, "invalid", str(recovery_path.resolve()), recovery_hash
    return None, "unattempted", "", ""


def analyze(
    raw_root: Path,
    results_dir: Path,
    *,
    baseline_raw_root: Path,
    baseline_recovery_root: Path | None = None,
) -> dict[str, Any]:
    definition, definition_paths = _load_definitions(
        raw_root, expected_design=design.CAMPAIGN_DESIGN
    )
    if any(definition.get(key) != value for key, value in design.descriptor().items()):
        raise ValueError("saved informed-mixture schedule differs from the registered design")
    objectives = tuple(definition["objectives"])

    baseline_definition, baseline_definition_paths = _load_definitions(
        baseline_raw_root, expected_design=baseline_design.CAMPAIGN_DESIGN
    )
    if any(
        baseline_definition.get(key) != value
        for key, value in baseline_design.descriptor().items()
    ):
        raise ValueError("saved undisclosed baseline schedule differs from its registered design")
    if tuple(baseline_definition["objectives"]) != objectives:
        raise ValueError("informed and undisclosed campaigns selected different objectives")
    recovery_definition = None
    recovery_definition_paths: list[Path] = []
    if baseline_recovery_root is not None and baseline_recovery_root.exists():
        recovery_definition, recovery_definition_paths = _load_definitions(
            baseline_recovery_root, expected_design=baseline_design.CAMPAIGN_DESIGN
        )
        if recovery_definition.get("campaign_tag") != baseline_runner.RECOVERY_TAG:
            raise ValueError("unexpected undisclosed baseline recovery tag")
        comparable_primary = {
            key: value for key, value in baseline_definition.items()
            if key not in {"campaign_tag", "campaign_id"}
        }
        comparable_recovery = {
            key: value for key, value in recovery_definition.items()
            if key not in {"campaign_tag", "campaign_id"}
        }
        if comparable_primary != comparable_recovery:
            raise ValueError("baseline recovery changed its frozen game or serving definition")

    results_dir.mkdir(parents=True, exist_ok=True)
    with (raw_root / ".analysis.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        inputs = [
            {"path": str(path.resolve()), "sha256": file_sha256(path)}
            for path in [*definition_paths, *baseline_definition_paths, *recovery_definition_paths]
        ]
        rows: list[dict[str, Any]] = []
        expected_paths: set[Path] = set()
        for shard in range(design.SHARD_COUNT):
            for task in design.tasks(objectives, shard):
                path = runner.game_path(raw_root, shard, task)
                expected_paths.add(path)
                journal_path = path.with_name("attempt.json")
                journal = load_artifact(journal_path) if journal_path.is_file() else None
                result, status, digest = _read_game(path, task, definition, runner.validate_game)
                if status == "unattempted" and journal is not None:
                    status = "pending" if journal.get("status") == "in_progress" else "failed"
                if journal is not None:
                    for key, value in asdict(task).items():
                        if journal.get(key) != value:
                            raise ValueError(f"task journal mismatch: {journal_path}")
                    inputs.append({"path": str(journal_path.resolve()), "sha256": file_sha256(journal_path)})
                score_key = f"{task.objective}_score_percent"
                score = gemma_scores(result)[score_key] if result else ""
                baseline_task = _baseline_task(task)
                baseline_result, baseline_status, baseline_path, baseline_hash = _baseline_game(
                    baseline_raw_root, baseline_task, baseline_definition,
                    baseline_recovery_root, recovery_definition,
                )
                baseline_score = (
                    gemma_scores(baseline_result)[score_key]
                    if baseline_result else ""
                )
                paired_delta = score - baseline_score if result and baseline_result else ""
                row = {
                    **asdict(task),
                    "task_id": task.task_id,
                    "shard_index": shard,
                    "n_gemma": task.n_gemma,
                    "status": status,
                    "gemma_score_percent": score,
                    "baseline_status": baseline_status,
                    "baseline_artifact_path": baseline_path,
                    "baseline_artifact_sha256": baseline_hash,
                    "baseline_score_percent": baseline_score,
                    "paired_delta_percent": paired_delta,
                    "artifact_path": str(path.resolve()),
                    "artifact_sha256": digest,
                    "error": "" if status == "valid" else ("artifact unavailable or invalid"),
                }
                if path.is_file():
                    inputs.append({"path": str(path.resolve()), "sha256": digest, "status": status})
                if baseline_path:
                    inputs.append({"path": baseline_path, "sha256": baseline_hash, "status": baseline_status})
                rows.append(row)

        unexpected = set(raw_root.glob("shard-*/games/**/game.json")) - expected_paths
        if unexpected:
            raise ValueError("unexpected or duplicate games outside the frozen informed schedule")

        support_rows: list[dict[str, Any]] = []
        cell_rows: list[dict[str, Any]] = []
        for objective in objectives:
            for role in design.CONDITIONS:
                for k in range(1, 9):
                    selected = [row for row in rows if row["objective"] == objective and row["role"] == role and row["k"] == k]
                    support_results = []
                    for support in design.SUPPORTS:
                        support_games = [row for row in selected if row["initial_correct_support"] == support]
                        valid = [row for row in support_games if row["status"] == "valid"]
                        paired = [row for row in support_games if row["paired_delta_percent"] != ""]
                        support_row = {
                            "objective": objective, "role": role, "k": k,
                            "k_r": k if role == "random" else 0,
                            "k_m": k if role == "majority" else 0,
                            "n_gemma": 9 - k,
                            "initial_correct_support": support,
                            "expected_games": 5,
                            "valid_games": len(valid),
                            "paired_games": len(paired),
                            "mean_gemma_score_percent": statistics.mean(r["gemma_score_percent"] for r in valid) if valid else "",
                            "mean_baseline_score_percent": statistics.mean(r["baseline_score_percent"] for r in paired) if paired else "",
                            "mean_paired_delta_percent": statistics.mean(r["paired_delta_percent"] for r in paired) if paired else "",
                        }
                        support_rows.append(support_row)
                        support_results.append(support_row)
                    all_current_supports = all(r["valid_games"] > 0 for r in support_results)
                    all_paired_supports = all(r["paired_games"] > 0 for r in support_results)
                    cell_deltas = [r["paired_delta_percent"] for r in selected if r["paired_delta_percent"] != ""]
                    mcse = ""
                    if all_paired_supports and len(cell_deltas) == 25:
                        replicate_means = [
                            statistics.mean(
                                row["paired_delta_percent"] for row in selected
                                if row["replicate"] == replicate
                            )
                            for replicate in range(1, 6)
                        ]
                        mcse = statistics.stdev(replicate_means) / (5 ** 0.5)
                    cell_rows.append({
                        "objective": objective, "role": role, "k": k,
                        "k_r": k if role == "random" else 0,
                        "k_m": k if role == "majority" else 0,
                        "n_gemma": 9 - k,
                        "expected_games": 25,
                        "valid_games": sum(r["valid_games"] for r in support_results),
                        "paired_games": sum(r["paired_games"] for r in support_results),
                        "supports_represented": sum(r["valid_games"] > 0 for r in support_results),
                        "coverage": "complete" if sum(r["valid_games"] for r in support_results) == 25 else "partial" if all_current_supports else "missing_supports",
                        "mean_gemma_score_percent": statistics.mean(r["mean_gemma_score_percent"] for r in support_results) if all_current_supports else "",
                        "mean_baseline_score_percent": statistics.mean(r["mean_baseline_score_percent"] for r in support_results) if all_paired_supports else "",
                        "mean_paired_delta_percent": statistics.mean(r["mean_paired_delta_percent"] for r in support_results) if all_paired_supports else "",
                        "paired_delta_mcse_percent": mcse,
                    })

        write_csv(results_dir / "games.csv", rows)
        write_csv(results_dir / "support-scores.csv", support_rows)
        write_csv(results_dir / "cell-scores.csv", cell_rows)
        provenance = {
            "analysis_id": design.CAMPAIGN_DESIGN,
            "campaign_tag": definition["campaign_tag"],
            "campaign_definition_sha256": runner.fingerprint(definition),
            "definition": definition,
            "raw_root": str(raw_root.resolve()),
            "baseline_raw_root": str(baseline_raw_root.resolve()),
            "baseline_recovery_root": str(baseline_recovery_root.resolve()) if baseline_recovery_root and baseline_recovery_root.exists() else None,
            "inputs": inputs,
            "scoring": {
                "population": "Gemma agents only",
                "states": "R0--R14",
                "individual": "100 * sum(correct Gemma agents over states) / (15 * G)",
                "aggregation": "within each support average valid games, then equally average the five supports",
                "paired_comparison": "same role count, support, and V2 baseline seed; recovered baseline artifacts are included when registered",
                "failures": "excluded from scores; missing supports leave cell scores unavailable",
            },
            "coverage": {
                "valid": sum(row["status"] == "valid" for row in rows),
                "failed": sum(row["status"] == "failed" for row in rows),
                "invalid": sum(row["status"] == "invalid" for row in rows),
                "pending": sum(row["status"] == "pending" for row in rows),
                "unattempted": sum(row["status"] == "unattempted" for row in rows),
                "paired": sum(row["paired_delta_percent"] != "" for row in rows),
                "valid_baseline": sum(row["baseline_status"] == "valid" for row in rows),
            },
            "sources": {
                str(path.relative_to(REPOSITORY_ROOT)): file_sha256(path)
                for path in (
                    REPOSITORY_ROOT / "consensus_dynamics/experiment.py",
                    REPOSITORY_ROOT / "consensus_dynamics/gemma_online_disclosed_mixture.py",
                    REPOSITORY_ROOT / "consensus_dynamics/validation.py",
                    REPOSITORY_ROOT / "consensus_dynamics/gemma_online_mixture.py",
                    REPOSITORY_ROOT / "scripts/experiments/robustness/run_gemma4_online_disclosed_mixture_v1.py",
                    Path(__file__),
                )
            },
            "outputs": {
                name: {"sha256": file_sha256(results_dir / name)}
                for name in ("games.csv", "support-scores.csv", "cell-scores.csv")
            },
        }
        runner.atomic_json(results_dir / "provenance.json", provenance)
        return provenance


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--baseline-raw-root", type=Path, default=(
        REPOSITORY_ROOT / "vllm-results" / baseline_design.CAMPAIGN_DESIGN / baseline_design.DEFAULT_TAG
    ))
    parser.add_argument("--baseline-recovery-root", type=Path, default=(
        REPOSITORY_ROOT / "vllm-results" / baseline_design.CAMPAIGN_DESIGN / baseline_runner.RECOVERY_TAG
    ))
    args = parser.parse_args(argv)
    output = args.results_dir or REPOSITORY_ROOT / "results" / design.CAMPAIGN_DESIGN / args.raw_root.name
    result = analyze(
        args.raw_root,
        output,
        baseline_raw_root=args.baseline_raw_root,
        baseline_recovery_root=args.baseline_recovery_root,
    )
    print(json.dumps({"results_dir": str(output), "coverage": result["coverage"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
