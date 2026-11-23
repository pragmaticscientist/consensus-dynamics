"""Join validated individual V2 baselines and correct-majority games for plotting."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

from consensus_dynamics.experiment import build_design, build_exact_initial_votes
from consensus_dynamics.open_weight_campaign import OPEN_WEIGHT_COMPARISON_SEEDS
from consensus_dynamics.paths import REPOSITORY_ROOT
from consensus_dynamics.validation import validate_artifact
from consensus_dynamics.vllm_model_registry import VLLM_MODEL_SPECS
from scripts.analysis.analyze_open_weight_comparison_50 import score_states


ANALYSIS_ID = "gemma-luna-v2-individual-initial-support-v1"
MODELS = ("gpt-6-luna", "gemma4-31b")
DISPLAY_NAMES = {"gpt-6-luna": "Luna", "gemma4-31b": "Gemma"}
SEEDS = OPEN_WEIGHT_COMPARISON_SEEDS
GROUPS = (("Wrong majority", (1, 2, 3, 4)), ("Tie", (5,)), ("Correct majority", (6, 7, 8, 9)))
BASELINE_ANALYSIS = "open-weight-v2-comparison-50-luna-extension-analysis-v2"
CORRECT_MAJORITY_TAG = "v2-correct-majority-azzurra-r1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def prepare(repo_root: Path, baseline_artifact_root: Path, output_dir: Path) -> dict:
    inputs = {}

    def remember(path: Path, expected: str | None = None) -> str:
        digest = sha256(path)
        if expected is not None and digest != expected:
            raise ValueError(f"input hash mismatch: {path}")
        inputs[str(path.resolve())] = digest
        return digest

    baseline = repo_root / "results" / BASELINE_ANALYSIS
    provenance_path = baseline / "provenance.json"
    remember(provenance_path)
    provenance = json.loads(provenance_path.read_text())
    baseline_manifest = baseline / "cohort-manifest.json"
    remember(baseline_manifest, provenance["cohort_manifest"]["sha256"])
    canonical = json.dumps(json.loads(baseline_manifest.read_text()), sort_keys=True, separators=(",", ":"))
    if hashlib.sha256(canonical.encode()).hexdigest() != provenance["input_manifest_sha256"]:
        raise ValueError("baseline canonical input manifest hash mismatch")
    baseline_csv = baseline / "online-game-rewards.csv"
    remember(baseline_csv, provenance["outputs"][baseline_csv.name]["sha256"])
    records = []
    for row in read_csv(baseline_csv):
        if row["model"] in MODELS and row["objective"] == "individual":
            records.append({
                "model": row["model"], "support": int(row["initial_correct_support"]),
                "replicate": int(row["replicate"]), "seed": int(row["seed"]),
                "artifact": baseline_artifact_root / row["artifact_path"],
                "sha256": row["artifact_sha256"], "recorded_reward": float(row["individual_reward"]),
                "campaign": "frozen_v2_supports_1_to_5",
            })
    if len(records) != 100 or any(row["support"] not in range(1, 6) for row in records):
        raise ValueError("expected 100 baseline games: two models, five supports, ten seeds")

    for model in MODELS:
        directory = repo_root / "results/v2-correct-majority-40-v1" / CORRECT_MAJORITY_TAG / model
        coverage_path = directory / "coverage.json"
        remember(coverage_path)
        coverage = json.loads(coverage_path.read_text())
        if coverage.get("validated") != 80 or coverage.get("complete") is not True:
            raise ValueError(f"correct-majority cohort is incomplete for {model}")
        covered = {str(Path(path).resolve()): digest for path, digest in coverage["artifact_sha256"].items()}
        table = directory / "game-scores.csv"
        remember(table)
        selected = [row for row in read_csv(table) if row["objective"] == "individual"]
        if len(selected) != 40:
            raise ValueError("expected forty individual correct-majority games per model")
        for row in selected:
            path = Path(row["artifact"])
            if covered.get(str(path.resolve())) != row["sha256"]:
                raise ValueError("correct-majority score row is not hash-bound to validated coverage")
            records.append({
                "model": model, "support": int(row["initial_correct_support"]),
                "replicate": int(row["replicate"]), "seed": int(row["seed"]),
                "artifact": path, "sha256": row["sha256"],
                "recorded_reward": float(row["individual_reward"]),
                "campaign": "v2_correct_majority_40_v1",
            })

    expected = {(model, support, rep, seed) for model in MODELS for support in range(1, 10)
                for rep, seed in enumerate(SEEDS, 1)}
    found = [(r["model"], r["support"], r["replicate"], r["seed"]) for r in records]
    if len(found) != len(set(found)) or set(found) != expected:
        raise ValueError("combined figure cohort must have exactly 180 unique scheduled games")
    games, trajectories, selected_games = [], [], []
    matched_initial = {}
    for record in sorted(records, key=lambda r: (MODELS.index(r["model"]), r["support"], r["replicate"])):
        path = record["artifact"]
        remember(path, record["sha256"])
        payload = json.loads(path.read_text())
        validate_artifact(payload, label=str(path))
        config = payload["config"]
        expected_model = VLLM_MODEL_SPECS[record["model"]].served_model if record["model"] == "gemma4-31b" else record["model"]
        settings = {
            "model": expected_model, "prompt_version": "v2", "prompt_condition": None,
            "memory_condition": None, "instruction_variant": "individual_goal",
            "protocol_variant": "open_weight_comparison_50_v1",
            "initialization": "exact_correct_support", "initial_correct_support": record["support"],
            "num_rounds": 15, "post_consensus_rounds": None,
            "source_action_policy": "fixed_informed_source_stay",
        }
        if any(config.get(key) != value for key, value in settings.items()) or payload["seed"] != record["seed"]:
            raise ValueError(f"figure input does not match the registered individual V2 game: {path}")
        if payload["protocol"] != "relative_feedback_stay_switch_individual_objective_v2_open_weight_comparison_50_v1":
            raise ValueError("unexpected protocol")
        rounds = payload["rounds"]
        if [state["round"] for state in rounds] != list(range(15)):
            raise ValueError("expected complete R0--R14 trajectories")
        design = build_design(record["seed"])
        initial = (payload["source_index"], payload["correct_bit"], tuple(rounds[0]["votes"]))
        expected_initial = (design.source_index, design.correct_bit,
                            build_exact_initial_votes(record["seed"], design, record["support"]))
        key = (record["support"], record["replicate"])
        if initial != expected_initial or matched_initial.setdefault(key, initial) != initial:
            raise ValueError("initial assignments are not matched across models")
        states = [[vote == payload["correct_bit"] for vote in state["votes"]] for state in rounds]
        reward, _ = score_states(states, source_index=payload["source_index"])
        if not math.isclose(reward, record["recorded_reward"], abs_tol=1e-7):
            raise ValueError("recomputed reward differs from its pinned score table")
        group = next(name for name, supports in GROUPS if record["support"] in supports)
        identity = {
            "model": record["model"], "objective": "individual", "group": group,
            "initial_correct_support": record["support"], "replicate": record["replicate"],
            "seed": record["seed"],
        }
        games.append({**identity, "individual_reward": reward, "final_correct_support": sum(states[-1]),
                      "artifact": str(path.resolve()), "sha256": record["sha256"], "campaign": record["campaign"]})
        selected_games.append(games[-1])
        trajectories.extend({**identity, "round": index, "correct_agents": sum(state)}
                            for index, state in enumerate(states))

    blocks, summary = [], []
    for model in MODELS:
        for group, supports in GROUPS:
            values = []
            for replicate, seed in enumerate(SEEDS, 1):
                selected = [row for row in games if row["model"] == model and row["group"] == group and row["replicate"] == replicate]
                if {row["initial_correct_support"] for row in selected} != set(supports):
                    raise ValueError("incomplete seed block")
                value = statistics.fmean(row["individual_reward"] for row in selected)
                values.append(value)
                blocks.append({"model": model, "group": group, "replicate": replicate, "seed": seed,
                               "support_subset": ",".join(map(str, supports)), "games": len(selected),
                               "individual_reward": value})
            mean = statistics.fmean(values)
            sem = statistics.stdev(values) / math.sqrt(len(values))
            summary.append({"model": model, "group": group, "support_subset": ",".join(map(str, supports)),
                            "games": len(supports) * len(SEEDS), "seed_blocks": len(SEEDS),
                            "mean": mean, "sem": sem, "lower": mean-sem, "upper": mean+sem,
                            "uncertainty": "mean +/- 1 SEM of support-averaged replicate-seed means"})

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"analysis_id": ANALYSIS_ID, "models": list(MODELS), "objective": "individual",
                "supports": list(range(1, 10)), "seeds": list(SEEDS), "selected_games": selected_games,
                "input_sha256": inputs, "heatmap_selection": "first three baseline replicate indices, matched across models and supports; no outcome-based selection"}
    manifest_path = output_dir / "cohort-manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("existing figure cohort differs; use a new output directory/version")
    write_json(manifest_path, manifest)
    for name, rows in (("game-scores.csv", games), ("trajectories.csv", trajectories),
                       ("seed-blocks.csv", blocks), ("group-summary.csv", summary)):
        write_csv(output_dir / name, rows)
    write_json(output_dir / "provenance.json", {
        "analysis_id": ANALYSIS_ID, "input_sha256": inputs,
        "outputs": {path.name: sha256(path) for path in sorted(output_dir.glob("*.csv"))},
        "cohort_manifest_sha256": sha256(manifest_path),
        "analysis_source_sha256": sha256(Path(__file__)),
        "reward_definition": "100 * correct uninformed agent-states / (9 * 15); source excluded; R0--R14",
        "heatmap_definition": "integer number of correct agents including the fixed correct source; no averaging",
        "uncertainty": "mean +/- 1 SEM across ten replicate seeds, after averaging the fixed support strata within each seed",
    })
    print(json.dumps({"games": len(games), "states": len(trajectories), "seed_blocks": len(blocks), "groups": summary}), flush=True)
    return {"games": games, "trajectories": trajectories, "blocks": blocks, "summary": summary, "manifest": manifest}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-artifact-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, default=REPOSITORY_ROOT / "results" / ANALYSIS_ID)
    args = parser.parse_args(argv)
    prepare(REPOSITORY_ROOT, args.baseline_artifact_root, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
