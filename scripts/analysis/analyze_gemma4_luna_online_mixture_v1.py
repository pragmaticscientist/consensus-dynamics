"""Validate saved Gemma/Luna mixtures and report both model groups and all agents."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import fcntl
import hashlib
from pathlib import Path
import statistics
from typing import Any

from consensus_dynamics import gemma_luna_online_mixture as design
from consensus_dynamics.paths import REPOSITORY_ROOT
from consensus_dynamics.validation import ValidationError, load_artifact
from scripts.analysis.analyze_gemma4_online_mixture_v1 import write_csv
from scripts.experiments.robustness import run_gemma4_luna_online_mixture_v1 as runner

GROUPS = ("gemma", "luna", "overall")
SCORE_KEYS = tuple(f"{group}_{objective}_score_percent"
                   for group in GROUPS for objective in design.OBJECTIVES)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def game_scores(result: dict[str, Any], task: design.Task, campaign_design: str = design.CAMPAIGN_DESIGN) -> dict[str, float]:
    design = runner.registered_design(campaign_design)
    _, gemma, luna = design.agent_groups(task)
    rounds = result["rounds"]
    if [row["round"] for row in rounds] != list(range(15)):
        raise ValueError("scores require all states R0--R14")
    scores = {}
    for group, indices in (("gemma", gemma), ("luna", luna), ("overall", tuple(range(10)))):
        counts = [sum(row["votes"][i] == result["correct_bit"] for i in indices) for row in rounds]
        scores[f"{group}_individual_score_percent"] = 100 * sum(counts) / (15 * len(indices))
        scores[f"{group}_collective_score_percent"] = 100 * sum(count == len(indices) for count in counts) / 15
    return scores


def coverage(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(row["status"] for row in rows)
    return {f"{status}_games": counts[status]
            for status in ("valid", "failed", "invalid", "pending", "unattempted")}


def aggregate(rows: list[dict[str, Any]], objectives: tuple[str, ...], campaign_design: str = design.CAMPAIGN_DESIGN):
    design = runner.registered_design(campaign_design)
    support_rows = []
    cell_rows = []
    for objective in objectives:
        for n_luna in design.LUNA_COUNTS:
            selected = [row for row in rows if (row["objective"], row["n_luna"]) == (objective, n_luna)]
            cell_supports = []
            for support in design.SUPPORTS:
                subset = [row for row in selected if row["initial_correct_support"] == support]
                valid = [row for row in subset if row["status"] == "valid"]
                summary = {
                    "objective": objective, "n_luna": n_luna, "n_gemma": 9 - n_luna,
                    "initial_correct_support": support, "expected_games": 5,
                    **coverage(subset),
                    **{f"mean_{key}": statistics.mean(row[key] for row in valid) if valid else ""
                       for key in SCORE_KEYS},
                }
                support_rows.append(summary)
                cell_supports.append(summary)
            valid = [row for row in selected if row["status"] == "valid"]
            represented = sum(row["valid_games"] > 0 for row in cell_supports)
            summary = {
                "objective": objective, "n_luna": n_luna, "n_gemma": 9 - n_luna,
                "expected_games": 25, **coverage(selected), "supports_represented": represented,
                "coverage": "complete" if len(valid) == 25 else "partial" if represented == 5 else "missing_supports",
            }
            for key in SCORE_KEYS:
                summary[f"mean_{key}"] = (
                    statistics.mean(row[f"mean_{key}"] for row in cell_supports) if represented == 5 else ""
                )
                summary[f"mcse_{key}"] = ""
                if len(valid) == 25:
                    paired = [statistics.mean(row[key] for row in valid if row["replicate"] == replicate)
                              for replicate in getattr(design, "REPLICATE_INDICES", range(1, 6))]
                    summary[f"mcse_{key}"] = statistics.stdev(paired) / (5 ** 0.5)
            cell_rows.append(summary)
    return support_rows, cell_rows


def analyze(raw_root: Path, results_dir: Path) -> dict[str, Any]:
    definition_path = raw_root / "definition.json"
    definition = load_artifact(definition_path)
    design = runner.registered_design(definition["campaign_design"])
    if any(definition.get(key) != value for key, value in design.descriptor().items()):
        raise ValueError("saved campaign differs from the registered Gemma/Luna design")
    objectives = tuple(definition["objectives"])
    selection = design.tasks(objectives)
    expected = {runner.game_path(raw_root, task).parent for task in selection}
    for filename in ("game.json", "attempt.json"):
        if any(path.parent not in expected for path in raw_root.glob(f"games/**/{filename}")):
            raise ValueError("unexpected artifact outside the frozen task schedule")
    results_dir.mkdir(parents=True, exist_ok=True)
    with (raw_root / ".analysis.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        inputs = [{"path": str(definition_path.resolve()), "sha256": file_sha256(definition_path)}]
        rows = []
        for task in selection:
            path = runner.game_path(raw_root, task)
            journal_path = path.with_name("attempt.json")
            journal = load_artifact(journal_path) if journal_path.exists() else None
            if journal is not None and any(journal.get(key) != value for key, value in asdict(task).items()):
                raise ValueError(f"task journal identity mismatch: {journal_path}")
            status = "unattempted"
            error = ""
            result = None
            if path.exists():
                try:
                    result = runner.validate_game(path, task, definition)
                    status = "valid"
                except (ValidationError, ValueError, KeyError, TypeError, OSError, runner.CampaignError) as exc:
                    error = str(exc)
                    status = "pending" if journal and journal.get("status") == "in_progress" else "failed" if journal and journal.get("status") == "failed" else "invalid"
            elif journal:
                status = "pending" if journal.get("status") == "in_progress" else "failed"
            row = {
                **asdict(task), "n_gemma": task.n_gemma, "task_id": task.task_id,
                "status": status, "error": error,
                **{key: "" for key in SCORE_KEYS},
                "artifact_path": str(path.resolve()),
                "artifact_sha256": file_sha256(path) if path.exists() else "",
                "estimated_api_cost_usd": "", "cost_accounting_complete": "",
            }
            if result is not None:
                row.update(game_scores(result, task, design.CAMPAIGN_DESIGN))
            if journal is not None or path.exists():
                try:
                    cost, complete = runner.usage_cost(path, task, definition)
                    row.update(estimated_api_cost_usd=cost, cost_accounting_complete=complete)
                except (ValueError, KeyError, TypeError, OSError, runner.CampaignError) as exc:
                    row.update(cost_accounting_complete=False, error=f"{error}; cost audit: {exc}".strip("; "))
            rows.append(row)
            for source in [path, journal_path, *sorted(path.parent.glob("luna-usage-agent-*.json"))]:
                if source.exists():
                    inputs.append({"path": str(source.resolve()), "sha256": file_sha256(source)})
        supports, cells = aggregate(rows, objectives, design.CAMPAIGN_DESIGN)
        outputs = {"games.csv": rows, "support-scores.csv": supports, "cell-scores.csv": cells}
        for name, records in outputs.items():
            write_csv(results_dir / name, records)
        provenance = {
            "analysis_id": design.CAMPAIGN_DESIGN, "generated_at": runner.utc_now(),
            "definition": definition, "definition_sha256": runner.fingerprint(definition),
            "raw_root": str(raw_root.resolve()), "inputs": inputs,
            "coverage": coverage(rows),
            "estimated_api_cost_usd": sum(row["estimated_api_cost_usd"] for row in rows
                                          if row["estimated_api_cost_usd"] != ""),
            "cost_accounting_complete": all(row["cost_accounting_complete"] is not False for row in rows),
            "scoring": {
                "states": "R0--R14, including external initial assignment",
                "groups": "Gemma only, Luna only, overall all ten including the fixed source",
                "individual": "100 * correct group-member states / (15 * group size)",
                "collective": "100 * states where every group member is correct / 15",
                "aggregation": "average valid games within support, then equally weight supports 1--5",
                "mcse": "standard error of five replicate means, each averaged across supports; complete cells only",
                "missing": "exclude invalid/failed games; no cell average if any support has no valid game",
            },
            "outputs": {name: {"sha256": file_sha256(results_dir / name)} for name in outputs},
            "analysis_source_sha256": file_sha256(Path(__file__)),
        }
        runner.atomic_json(results_dir / "provenance.json", provenance)
        return provenance


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path)
    args = parser.parse_args(argv)
    campaign = runner.registered_design(load_artifact(args.raw_root / "definition.json")["campaign_design"])
    destination = args.results_dir or REPOSITORY_ROOT / "results" / campaign.CAMPAIGN_DESIGN / args.raw_root.name
    result = analyze(args.raw_root, destination)
    print(result["coverage"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
