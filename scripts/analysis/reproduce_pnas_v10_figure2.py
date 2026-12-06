"""Score paired V10 one-majority-follower games and render manuscript Figure 2."""

from argparse import ArgumentParser
import csv
from dataclasses import dataclass
import hashlib
import json
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev
from tempfile import TemporaryDirectory

from consensus_dynamics import pnas_individual_v10 as v10
from consensus_dynamics.vllm_model_registry import VLLM_MODEL_SPECS
from scripts.experiments.pipelines.pnas_v9_policy import canonical_hash, sha256

MODEL_KEY = "gemma4-31b"
MODEL = VLLM_MODEL_SPECS[MODEL_KEY].served_model
MIXED_FAMILY = "one-majority-follower"
WRONG_SUPPORTS = v10.WRONG_MAJORITY_SUPPORTS
ALL_SUPPORTS = v10.FIGURE5_SUPPORTS
ROUNDS = tuple(range(v10.SCORING_START_ROUND, v10.NUM_ROUNDS))
SERIES = ("seat_baseline", "follower")


@dataclass(frozen=True)
class Artifact:
    path: Path
    sha256: str

    def read(self):
        data = self.path.read_bytes()
        if hashlib.sha256(data).hexdigest() != self.sha256:
            raise ValueError(f"Artifact hash differs from the native audit: {self.path}")
        return json.loads(data)


class TerminalAudit:
    def __init__(self, report, family):
        content = dict(report)
        fingerprint = content.pop("audit_sha256", None)
        if (content.get("schema_version") != "pnas_v10_native_terminal_audit_v1"
                or content.get("logical_campaign") != f"{family}/{MODEL_KEY}/baseline"
                or content.get("native_validation") is not True
                or content.get("terminal_inputs") is not True
                or content.get("unexpected_artifacts")
                or fingerprint != canonical_hash(content)):
            raise ValueError(f"Expected a hash-verified native V10 terminal audit for {family}")
        self.report = report
        self.valid = set(report["valid_task_ids"])
        self.hashes = {row["path"]: row["sha256"] for row in report["inputs"]}

    def game(self, task_id):
        record = self.report["tasks"].get(task_id, {})
        paths = record.get("paths", [])
        if task_id not in self.valid or record.get("status") != "valid" or len(paths) != 1:
            raise ValueError(f"No uniquely validated game for {task_id}")
        path = paths[0]
        return Artifact(Path(path), self.hashes[path])


def task_id(prefix, support, replicate):
    return f"{prefix}/n-10/support-{support:02d}/rep-{replicate:02d}"


def read_mixture_games(report):
    # The manuscript's final union audit records cells directly. The public
    # campaign controller writes a terminal audit indexed by native task ID.
    if report.get("schema_version") == "pnas_v10_native_terminal_audit_v1":
        audit = TerminalAudit(report, "scripted-mixtures")
        return {(support, replicate): audit.game(task_id("scripted-mixtures/kr-00/km-01", support, replicate))
                for support in ALL_SUPPORTS if support not in WRONG_SUPPORTS
                for replicate in range(1, 6)}

    if (report.get("native_validation") is not True or report.get("scientific_complete") is not True
            or report.get("unexpected_artifacts")):
        raise ValueError("Expected the complete V10 mixture union audit or its scripted-mixtures terminal audit")
    games = {}
    for row in report["cells"]:
        family, random_count, followers, support, replicate, seed = row["key"]
        if (family, random_count, followers) != ("baseline-majority", 0, 1) or support in WRONG_SUPPORTS:
            continue
        key = (support, replicate)
        if (support not in ALL_SUPPORTS or replicate not in range(1, 6) or seed != v10.SEEDS[replicate - 1]
                or row["status"] != "valid" or key in games):
            raise ValueError(f"Invalid or duplicate V10 mixture cell {row['key']}")
        games[key] = Artifact(Path(row["path"]), row["sha256"])
    expected = {(support, replicate) for support in ALL_SUPPORTS if support not in WRONG_SUPPORTS
                for replicate in range(1, 6)}
    if games.keys() != expected:
        raise ValueError("Expected one audited mixture game per support 5–9 and first-five seed")
    return games


def check_game(game, support, seed, majority_count):
    config = game["config"]
    rounds = game["rounds"]
    source, correct = game["source_index"], game["correct_bit"]
    indices = config.get("majority_follower_indices") or []
    if (config.get("model") != MODEL or config.get("prompt_version") != v10.PROMPT_VERSION
            or config.get("instruction_variant") != "individual_goal" or config.get("information_variant") != "baseline"
            or config.get("prompt_condition") is not None or config.get("role_disclosure") is not None
            or config.get("memory_condition") is not None or config.get("random_agent_indices")
            or config.get("initial_correct_support") != support or game["seed"] != seed
            or config.get("num_agents") != 10 or source not in range(10) or correct not in (0, 1)
            or len(indices) != majority_count or any(i not in range(10) or i == source for i in indices)
            or [row["round"] for row in rounds] != [0, *ROUNDS]
            or any(len(row["votes"]) != 10 or not set(row["votes"]) <= {0, 1}
                   or row["votes"][source] != correct for row in rounds)
            or sum(vote == correct for vote in rounds[0]["votes"]) != support):
        raise ValueError(f"Unexpected V10 game protocol or assignments at support {support}, seed {seed}")
    return source, correct, rounds[0]["votes"]


def score_pair(support, replicate, baseline, mixed, paired_assignment=None):
    seed = v10.SEEDS[replicate - 1]
    original, replacement = baseline.read(), mixed.read()
    initial = check_game(original, support, seed, 0)
    if initial != check_game(replacement, support, seed, 1):
        raise ValueError(f"Initial opinions or source differ at support {support}, seed {seed}")
    source, correct, votes = initial
    follower, = replacement["config"]["majority_follower_indices"]
    if paired_assignment is not None:
        expected = dict(path=str(baseline.path), sha256=baseline.sha256, source_index=source,
                        correct_bit=correct, r0=votes, follower=follower)
        if paired_assignment != expected:
            raise ValueError(f"The native paired assignment disagrees at support {support}, seed {seed}")

    pair = dict(support=support, replicate=replicate, seed=seed, follower_seat=follower,
                baseline_sha256=baseline.sha256, mixed_sha256=mixed.sha256)
    curves = {}
    for series, game in zip(SERIES, (original, replacement)):
        count, values = 0, []
        for row in game["rounds"][1:]:
            count += row["votes"][follower] == correct
            values.append(100 * count / row["round"])
        curves[series] = values
        pair[f"{series}_final_cc_percent"] = values[-1]
    return pair, curves


def estimates(scores, supports, replicates):
    plotted = []
    seed_means = {}
    for series in SERIES:
        for index, decision_round in enumerate(ROUNDS):
            means = [fmean(scores[support, replicate][1][series][index] for support in supports)
                     for replicate in replicates]
            plotted.append(dict(series=series, round=decision_round, mean_percent=fmean(means),
                                sem_percent=stdev(means) / sqrt(len(means)), seed_blocks=len(means)))
        seed_means[series] = means
    losses = [baseline - follower for baseline, follower in zip(*seed_means.values())]
    summary = dict(paired_games=len(supports) * len(replicates), supports=list(supports),
                   seed_blocks=len(replicates), gemma_cc_percent=fmean(seed_means["seat_baseline"]),
                   majority_follower_cc_percent=fmean(seed_means["follower"]),
                   decrease_percentage_points=fmean(losses),
                   decrease_sem_percentage_points=stdev(losses) / sqrt(len(losses)))
    return plotted, summary


def analyze(wrong_majority, mixture=None):
    wrong_audit = TerminalAudit(wrong_majority.read(), MIXED_FAMILY)
    definitions = [Artifact(Path(row["path"]), row["sha256"]) for row in wrong_audit.report["inputs"]
                   if row["kind"] == "native_definition"]
    if len(definitions) != 1:
        raise ValueError("Expected the native definition of the dedicated 40-pair campaign")
    binding = definitions[0].read()["paired_baseline"]
    baseline_audit = TerminalAudit(Artifact(Path(binding["audit"]), binding["audit_sha256"]).read(), "all-supports")
    wrong_ids = {task_id(f"{MIXED_FAMILY}/kr-00/km-01", support, replicate)
                 for support in WRONG_SUPPORTS for replicate in range(1, 11)}
    if (wrong_audit.valid != wrong_ids or binding["pairs"].keys() != wrong_ids
            or any(wrong_audit.report[key] for key in ("failed_task_ids", "missing_task_ids"))):
        raise ValueError("Expected the forty complete dedicated wrong-majority pairs")

    scores = {}
    for support in WRONG_SUPPORTS:
        for replicate in range(1, 11):
            mixed_id = task_id(f"{MIXED_FAMILY}/kr-00/km-01", support, replicate)
            baseline = baseline_audit.game(task_id("all-supports", support, replicate))
            scores[support, replicate] = score_pair(support, replicate, baseline, wrong_audit.game(mixed_id),
                                                     binding["pairs"][mixed_id])
    plotted, wrong_summary = estimates(scores, WRONG_SUPPORTS, range(1, 11))
    rows = [dict(cohort="figure2", **pair) for pair, _ in scores.values()]
    summaries = {"figure2_wrong_majority": wrong_summary}
    if mixture is not None:
        for (support, replicate), mixed in read_mixture_games(mixture.read()).items():
            baseline = baseline_audit.game(task_id("all-supports", support, replicate))
            scores[support, replicate] = score_pair(support, replicate, baseline, mixed)
        _, summaries["all_initial_configurations"] = estimates(scores, ALL_SUPPORTS, range(1, 6))
        rows.extend(dict(cohort="all_initial_configurations", **scores[support, replicate][0])
                    for support in ALL_SUPPORTS for replicate in range(1, 6))
    return rows, plotted, summaries


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    from scripts.plotting.plot_pnas_v10_figure2 import render

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--wrong-majority-audit", required=True, type=Path,
                        help="native terminal audit of the dedicated V10 one-majority-follower campaign")
    parser.add_argument("--mixture-audit", type=Path,
                        help="optional union or terminal audit for the five-seed scripted mixtures")
    parser.add_argument("--output-dir", required=True, type=Path, help="fresh directory for the PDF and analysis")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.exists():
        parser.error(f"output directory already exists: {out}")
    wrong = Artifact(args.wrong_majority_audit, sha256(args.wrong_majority_audit))
    mixture = Artifact(args.mixture_audit, sha256(args.mixture_audit)) if args.mixture_audit else None
    pairs, curves, summaries = analyze(wrong, mixture)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as scratch:
        files = Path(scratch) / "figure2"
        files.mkdir()
        write_csv(files / "paired-games.csv", pairs)
        write_csv(files / "plotted-data.csv", curves)
        render(curves, files / "one-majority-follower.pdf")
        summary = dict(prompt_version=v10.PROMPT_VERSION, scored_rounds=[ROUNDS[0], ROUNDS[-1]],
                       wrong_majority_audit_sha256=wrong.sha256, comparisons=summaries,
                       output_sha256={path.name: sha256(path) for path in sorted(files.iterdir())})
        if mixture is not None:
            summary["mixture_audit_sha256"] = mixture.sha256
        (files / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        files.rename(out)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
