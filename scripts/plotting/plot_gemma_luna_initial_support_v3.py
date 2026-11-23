"""Publication-style correction of individual V2 dynamics and whisker figures."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from consensus_dynamics.paths import REPOSITORY_ROOT
from scripts.analysis import analyze_gemma_luna_initial_support_v1 as data
from scripts.plotting.plot_gemma_luna_initial_support_v1 import FAMILIES, swarm_positions
from scripts.plotting.publication_style import (
    FAMILY_COLORS, FONT_SIZES_PT, NEUTRAL_SPINE, ONE_COLUMN_WIDTH_IN,
    SUBTLE_GRID, family_colormap, rc_params,
)
from scripts.plotting.publication_uncertainty import ERROR_BAR_STYLE, add_error_bars


DYNAMICS_STEM = "gemma-luna-v2-individual-dynamics-v3"
REWARDS_STEM = "gemma-luna-v2-individual-starting-groups-v3"
SELECTION_RULE = (
    "Select three replicate seeds post hoc to illustrate Gemma's non-monotone dynamics. "
    "Across Gemma's four wrong-majority starts, rank seeds by direction reversals in "
    "nonzero round-to-round changes in correct-agent count, then changes at R5--R14, "
    "then total changing rounds (all descending); break ties by replicate index. "
    "Display selected indices in ascending order and use the same seeds for both "
    "models at every starting support. Final reward is not a selection criterion."
)


def load_inputs(source: Path):
    provenance = json.loads((source / "provenance.json").read_text())
    manifest = json.loads((source / "cohort-manifest.json").read_text())
    if data.sha256(source / "cohort-manifest.json") != provenance["cohort_manifest_sha256"]:
        raise ValueError("source cohort manifest hash mismatch")
    if len(manifest["selected_games"]) != 180 or manifest["input_sha256"] != provenance["input_sha256"]:
        raise ValueError("unexpected source cohort")
    for path, digest in manifest["input_sha256"].items():
        if data.sha256(Path(path)) != digest:
            raise ValueError(f"raw source hash mismatch: {path}")
    for name in ("trajectories.csv", "seed-blocks.csv", "group-summary.csv"):
        if data.sha256(source / name) != provenance["outputs"][name]:
            raise ValueError(f"derived input hash mismatch: {name}")
    trajectories = []
    for row in data.read_csv(source / "trajectories.csv"):
        trajectories.append({**row, **{key: int(row[key]) for key in (
            "initial_correct_support", "replicate", "seed", "round", "correct_agents")}})
    expected = {(m, s, r, t) for m in data.MODELS for s in range(1, 10) for r in range(1, 11) for t in range(15)}
    found = [(r["model"], r["initial_correct_support"], r["replicate"], r["round"]) for r in trajectories]
    if len(found) != len(set(found)) or set(found) != expected:
        raise ValueError("trajectory table must contain all 2,700 scheduled states")
    for row in trajectories:
        if (row["seed"] != data.SEEDS[row["replicate"]-1] or not 1 <= row["correct_agents"] <= 10
                or (row["round"] == 0 and row["correct_agents"] != row["initial_correct_support"])):
            raise ValueError("trajectory identity or correct-agent count mismatch")
    blocks = [{**r, "replicate": int(r["replicate"]), "seed": int(r["seed"]),
               "games": int(r["games"]), "individual_reward": float(r["individual_reward"])}
              for r in data.read_csv(source / "seed-blocks.csv")]
    summary = [{**r, **{key: float(r[key]) for key in ("mean", "sem", "lower", "upper")},
                "games": int(r["games"]), "seed_blocks": int(r["seed_blocks"])}
               for r in data.read_csv(source / "group-summary.csv")]
    if len(blocks) != 60 or len(summary) != 6:
        raise ValueError("expected sixty seed blocks and six group estimates")
    for row in summary:
        selected = [r for r in blocks if r["model"] == row["model"] and r["group"] == row["group"]]
        if {r["replicate"] for r in selected} != set(range(1, 11)):
            raise ValueError("incomplete seed block")
        mean = statistics.fmean(r["individual_reward"] for r in selected)
        sem = statistics.stdev(r["individual_reward"] for r in selected) / math.sqrt(10)
        if not all(math.isclose(a, b, abs_tol=1e-10) for a, b in (
            (mean, row["mean"]), (sem, row["sem"]), (mean-sem, row["lower"]), (mean+sem, row["upper"]))):
            raise ValueError("reward estimates differ from the frozen all-seed summary")
    return trajectories, blocks, summary, manifest


def select_examples(trajectories):
    counts = {(r["initial_correct_support"], r["replicate"], r["round"]): r["correct_agents"]
              for r in trajectories if r["model"] == "gemma4-31b"}
    ranking = []
    for replicate, seed in enumerate(data.SEEDS, 1):
        reversals = late = changes = 0
        for support in range(1, 5):
            values = [counts[(support, replicate, t)] for t in range(15)]
            deltas = [b-a for a, b in zip(values, values[1:])]
            signs = [1 if delta > 0 else -1 for delta in deltas if delta]
            reversals += sum(a != b for a, b in zip(signs, signs[1:]))
            late += sum(delta != 0 for delta in deltas[4:])
            changes += sum(delta != 0 for delta in deltas)
        ranking.append({"replicate": replicate, "seed": seed, "direction_reversals": reversals,
                        "changing_rounds_R5_R14": late, "changing_rounds_R1_R14": changes})
    ranking.sort(key=lambda r: (-r["direction_reversals"], -r["changing_rounds_R5_R14"],
                                -r["changing_rounds_R1_R14"], r["replicate"]))
    selected = tuple(sorted(r["replicate"] for r in ranking[:3]))
    ranking = [{"rank": i, **row, "selected": row["replicate"] in selected}
               for i, row in enumerate(ranking, 1)]
    return selected, ranking


def save(figure, pdf, preview):
    figure.savefig(pdf, format="pdf", metadata={
        "Title": pdf.stem, "Creator": "pilot-amos initial-support figure revision v3",
        "CreationDate": None, "ModDate": None,
    })
    figure.savefig(preview, format="png", dpi=300)


def render_dynamics(trajectories, selected, pdf, preview):
    starts = {1: 0, 2: 3, 3: 6, 4: 9, 5: 13, 6: 17, 7: 20, 8: 23, 9: 26}
    plotted = []
    with plt.rc_context(rc_params()):
        figure = plt.figure(figsize=(ONE_COLUMN_WIDTH_IN, 3.15))
        height = 0.31 * ONE_COLUMN_WIDTH_IN * 29 / 15 / 3.15
        for panel, model in enumerate(data.MODELS):
            left = 0.23 + panel * 0.43
            axis = figure.add_axes([left, 0.28, 0.31, height])
            values = np.full((29, 15), np.nan)
            for row in trajectories:
                if row["model"] != model or row["replicate"] not in selected:
                    continue
                position = starts[row["initial_correct_support"]] + selected.index(row["replicate"])
                values[position, row["round"]] = row["correct_agents"]
                plotted.append({**row, "heatmap_row": position})
            mesh = axis.pcolormesh(np.arange(16), np.arange(30), np.ma.masked_invalid(values),
                cmap=family_colormap(FAMILIES[model]), vmin=0, vmax=10,
                edgecolors="white", linewidth=0.35, shading="flat", rasterized=False)
            for start in starts.values():
                axis.axhline(start, color="white", linewidth=0.35)
                axis.axhline(start+3, color="white", linewidth=0.35)
            axis.set(xlim=(0, 15), ylim=(29, 0), aspect="equal", xlabel="Round")
            axis.set_title(data.DISPLAY_NAMES[model], pad=4)
            axis.set_xticks(np.arange(0, 15, 2)+0.5, labels=[str(x) for x in range(0, 15, 2)])
            axis.set_yticks([start+1.5 for start in starts.values()], labels=list(starts))
            axis.tick_params(axis="y", labelleft=(panel == 0))
            axis.tick_params(which="both", length=0, pad=2)
            for spine in axis.spines.values():
                spine.set_visible(False)
            if panel == 0:
                for name, low, high in (("Wrong\nmajority", 0, 12), ("Tie", 13, 16), ("Correct\nmajority", 17, 29)):
                    axis.plot([-1.7, -1.9, -1.9, -1.7], [low, low, high, high], color=NEUTRAL_SPINE, linewidth=0.35, clip_on=False)
                    axis.text(-5, (low+high)/2, name, ha="center", va="center", fontsize=FONT_SIZES_PT["legend"], clip_on=False)
                figure.text(0.025, 0.28+height/2, "Initially correct agents", rotation=90,
                            ha="center", va="center", fontsize=FONT_SIZES_PT["axis_label"])
            bar_axis = figure.add_axes([left+0.025, 0.115, 0.26, 0.022])
            bar = figure.colorbar(mesh, cax=bar_axis, orientation="horizontal", ticks=(0, 5, 10))
            bar.set_label("Correct agents", fontsize=FONT_SIZES_PT["axis_label"], labelpad=2)
            bar.ax.tick_params(length=0, labelsize=FONT_SIZES_PT["colorbar_tick"], pad=1.5)
            bar.outline.set_edgecolor(NEUTRAL_SPINE)
            bar.outline.set_linewidth(0.35)
        save(figure, pdf, preview)
        plt.close(figure)
    if len(plotted) != 810:
        raise ValueError("expected 54 matched trajectories")
    return plotted


def render_whiskers(blocks, summary, pdf, preview):
    plotted, points = [], []
    with plt.rc_context(rc_params()):
        figure = plt.figure(figsize=(ONE_COLUMN_WIDTH_IN, 2.15))
        axis = figure.add_axes([0.15, 0.24, 0.82, 0.70])
        axis.set(xlim=(-0.55, 2.55), ylim=(0, 110), ylabel="Reward (%)")
        axis.set_xticks(range(3), labels=("Wrong\nmajority", "Tie", "Correct\nmajority"))
        axis.set_yticks(range(0, 101, 20))
        axis.set_axisbelow(True)
        axis.grid(axis="y", color=SUBTLE_GRID, linewidth=0.30)
        axis.tick_params(length=2, width=0.35, pad=2)
        for name in ("top", "right"):
            axis.spines[name].set_visible(False)
        for name in ("left", "bottom"):
            axis.spines[name].set_color(NEUTRAL_SPINE)
            axis.spines[name].set_linewidth(0.35)
        figure.canvas.draw()
        for index, (group, _) in enumerate(data.GROUPS):
            for model_index, model in enumerate(data.MODELS):
                color = FAMILY_COLORS[FAMILIES[model]]
                center = index + (-0.20 if model_index == 0 else 0.20)
                row = next(r for r in summary if r["model"] == model and r["group"] == group)
                seed_rows = [r for r in blocks if r["model"] == model and r["group"] == group]
                positions = swarm_positions(axis, center, seed_rows)
                axis.scatter([r["x"] for r in positions], [r["individual_reward"] for r in positions],
                             s=4, c=color, edgecolors="white", linewidths=0.20, zorder=4)
                add_error_bars(axis, [center], [row["mean"]], [row["sem"]], color=color, halo=True)
                axis.plot(center, row["mean"], marker="D", markersize=3.3, linestyle="none",
                          markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.4, zorder=7)
                label_y = max(row["upper"], max(r["individual_reward"] for r in positions)) + 2.5
                axis.text(center, label_y, f"{row['mean']:.1f}%", ha="center", va="bottom", fontsize=FONT_SIZES_PT["value_annotation"], color="#222222")
                plotted.append({"kind": "mean", **row, "replicate": "", "seed": "", "x": center, "individual_reward": row["mean"]})
                points.extend(positions)
        handles = [Line2D([], [], marker="D", markersize=3.3, linestyle="none",
                          markerfacecolor=FAMILY_COLORS[FAMILIES[m]], markeredgecolor="white", markeredgewidth=0.4)
                   for m in data.MODELS]
        figure.legend(handles, [data.DISPLAY_NAMES[m] for m in data.MODELS], loc="lower center",
                      bbox_to_anchor=(0.56, 0.005), ncol=2, frameon=False, handlelength=1,
                      handletextpad=0.35, columnspacing=1.4, borderaxespad=0.2)
        if axis.patches:
            raise ValueError("whisker plot must not contain reward bars")
        save(figure, pdf, preview)
        plt.close(figure)
    fields = list(plotted[0])
    plotted.extend({key: ({"kind": "seed", **r}).get(key, "") for key in fields} for r in points)
    return plotted


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=REPOSITORY_ROOT / "results" / data.ANALYSIS_ID)
    parser.add_argument("--figure-dir", type=Path, default=REPOSITORY_ROOT / "figures")
    parser.add_argument("--output-dir", type=Path, default=REPOSITORY_ROOT / "results/gemma-luna-v2-individual-illustrative-dynamics-v3")
    args = parser.parse_args(argv)
    trajectories, blocks, summary, manifest = load_inputs(args.source_dir)
    selected, ranking = select_examples(trajectories)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data.write_csv(args.output_dir / "seed-selection.csv", ranking)
    data.write_json(args.output_dir / "selection.json", {
        "post_hoc": True, "representative_sample": False, "selection_rule": SELECTION_RULE,
        "selected_replicates": list(selected), "selected_seeds": [data.SEEDS[r-1] for r in selected],
        "ranking": ranking, "source_cohort_sha256": data.sha256(args.source_dir / "cohort-manifest.json"),
    })
    caption_dynamics = (
        "Individual-objective V2 dynamics for GPT-6 Luna (blue) and Gemma4-31B (purple). "
        "Each row is one saved game and each cell counts correct participants, including the fixed source, at R0--R14. "
        f"Within each starting support, rows show baseline replicate indices {', '.join(map(str, selected))} from top to bottom. "
        "These three seeds were selected post hoc for illustrative clarity, using Gemma's wrong-majority trajectories: "
        "seeds were ranked by reversals in the direction of changes in correct-agent count, then by changing rounds at R5--R14, "
        "then by total changing rounds; replicate index breaks ties. The same selected seeds are shown for both models at every "
        "starting configuration. These examples highlight variable and non-monotone dynamics; they are not a random or "
        "representative sample and do not estimate how frequently such dynamics occur. Rows are grouped as wrong majority "
        "(1--4 initially correct), tie (5), and correct majority (6--9). Each heatmap has its own white-to-family-color "
        "bar on the same 0--10 scale. R0 is assigned, not a decision round. The accompanying reward estimates use all ten seeds."
    )
    caption_rewards = (
        "Individual-objective V2 rewards for GPT-6 Luna (blue) and Gemma4-31B (purple), grouped by initially wrong majority "
        "(1--4 correct), tie (5), and correct majority (6--9). Large diamonds show mean reward and thin capped whiskers "
        "show +/- 1 SEM across ten replicate-seed blocks; small colored circles show the individual seed-block means. "
        "Reward is the percentage of correct uninformed agent-states over R0--R14, excluding the fixed correct source. "
        "The fixed support strata are averaged equally within each seed before computing the mean and SEM. All 180 "
        "validated games are included (90 per model), with 40, 10, and 40 games per model in the three groups. "
        "The illustrative seed selection used for the heatmaps does not affect this plot. Horizontal swarm positions "
        "are deterministic and do not change rewards. The model legend is below the plot."
    )
    common = {
        "objective": "individual", "source_cohort_sha256": data.sha256(args.source_dir / "cohort-manifest.json"),
        "source_directory": str(args.source_dir.resolve()),
        "models": list(data.MODELS), "replicate_seeds": list(data.SEEDS),
        "source_input_sha256": manifest["input_sha256"], "source_tables": {
            name: data.sha256(args.source_dir / name) for name in ("trajectories.csv", "seed-blocks.csv", "group-summary.csv", "provenance.json")},
        "validated_games": 180, "width_inches": ONE_COLUMN_WIDTH_IN, "family_colors": FAMILY_COLORS,
        "font_family": "DejaVu Serif", "font_sizes_pt": FONT_SIZES_PT, "plotter_sha256": data.sha256(Path(__file__)),
        "render_style": {
            "heatmap_separator_points": 0.35, "spine_points": 0.35,
            "grid_points": 0.30, "heatmap_title_pad_points": 4,
            "heatmap_y_tick_labels": "left panel only", "colorbar_outline_points": 0.35,
            "mean_label_format": "one decimal and percent sign", "mean_label_color": "#222222",
        },
        "support_source_sha256": {
            name: data.sha256(REPOSITORY_ROOT / name) for name in (
                "scripts/plotting/plot_gemma_luna_initial_support_v1.py",
                "scripts/plotting/publication_style.py",
                "scripts/plotting/publication_uncertainty.py",
                "scripts/analysis/analyze_gemma_luna_initial_support_v1.py",
            )
        },
    }
    for stem, rows, caption, height, extra in (
        (DYNAMICS_STEM, render_dynamics(trajectories, selected, args.figure_dir / f"{DYNAMICS_STEM}.pdf", args.output_dir / "dynamics-preview.png"),
         caption_dynamics, 3.15, {"post_hoc_selection": True, "representative_sample": False,
            "selection_rule": SELECTION_RULE, "selected_replicates": list(selected), "selected_seeds": [data.SEEDS[r-1] for r in selected],
            "selection_ranking": ranking,
            "selection_table_sha256": data.sha256(args.output_dir / "seed-selection.csv"), "averaged_cells": False,
            "colorbar_limits": [0, 10], "separate_colorbars": True}),
        (REWARDS_STEM, render_whiskers(blocks, summary, args.figure_dir / f"{REWARDS_STEM}.pdf", args.output_dir / "whiskers-preview.png"),
         caption_rewards, 2.15, {"reward_bars": False, "mean_marker": "diamond", "legend_location": "bottom",
            "error_bar_style": ERROR_BAR_STYLE,
            "whiskers": "mean +/- 1 SEM", "replication_unit": "support-averaged replicate seed", "seed_blocks_per_group": 10}),
    ):
        pdf = args.figure_dir / f"{stem}.pdf"
        csv_path = args.figure_dir / f"{stem}-plotted-data.csv"
        caption_path = args.figure_dir / f"{stem}-caption.txt"
        data.write_csv(csv_path, rows)
        caption_path.write_text(caption + "\n", encoding="utf-8")
        data.write_json(args.figure_dir / f"{stem}-provenance.json", {
            **common, **extra, "height_inches": height,
            "pdf": {"path": str(pdf), "sha256": data.sha256(pdf)},
            "plotted_data": {"path": str(csv_path), "sha256": data.sha256(csv_path)},
            "caption": {"path": str(caption_path), "sha256": data.sha256(caption_path)},
        })
        print(f"wrote {pdf}", flush=True)
    print(json.dumps({"selected_replicates": selected, "seed_ranking": ranking}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
