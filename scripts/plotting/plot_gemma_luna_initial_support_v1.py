"""Individual V2 initial-state dynamics and seed-block reward figures."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from consensus_dynamics.paths import REPOSITORY_ROOT
from scripts.analysis import analyze_gemma_luna_initial_support_v1 as data
from scripts.plotting.publication_style import (
    FAMILY_COLORS, FONT_SIZES_PT, NEUTRAL_SPINE, ONE_COLUMN_WIDTH_IN,
    SUBTLE_GRID, family_colormap, rc_params,
)
from scripts.plotting.publication_uncertainty import add_error_bars


FAMILIES = {"gpt-6-luna": "luna", "gemma4-31b": "gemma"}
EXAMPLE_REPLICATES = (1, 2, 3)
DYNAMICS_STEM = "gemma-luna-v2-individual-dynamics-v1"
REWARDS_STEM = "gemma-luna-v2-individual-starting-groups-v1"


def save_figure(figure, pdf, preview):
    figure.savefig(pdf, format="pdf", metadata={
        "Title": pdf.stem, "Creator": "pilot-amos initial-support dynamics plotter v1",
        "CreationDate": None, "ModDate": None,
    })
    figure.savefig(preview, format="png", dpi=300)


def render_dynamics(trajectories, pdf, preview):
    # The same three predeclared replicate indices are shown in every support.
    starts = {1: 0, 2: 3, 3: 6, 4: 9, 5: 13, 6: 17, 7: 20, 8: 23, 9: 26}
    plotted = []
    with plt.rc_context(rc_params()):
        figure = plt.figure(figsize=(ONE_COLUMN_WIDTH_IN, 3.15))
        plot_width = 0.31
        plot_height = plot_width * ONE_COLUMN_WIDTH_IN * 29 / 15 / 3.15
        for panel, model in enumerate(data.MODELS):
            left = 0.23 + panel * 0.43
            axis = figure.add_axes([left, 0.28, plot_width, plot_height])
            values = np.full((29, 15), np.nan)
            for row in trajectories:
                if row["model"] != model or row["replicate"] not in EXAMPLE_REPLICATES:
                    continue
                position = starts[row["initial_correct_support"]] + row["replicate"] - 1
                values[position, row["round"]] = row["correct_agents"]
                plotted.append({**row, "heatmap_row": position})
            mesh = axis.pcolormesh(
                np.arange(16), np.arange(30), np.ma.masked_invalid(values),
                cmap=family_colormap(FAMILIES[model]), vmin=0, vmax=10,
                edgecolors="white", linewidth=0.10, shading="flat", rasterized=False,
            )
            for support, start in starts.items():
                axis.axhline(start, color="white", linewidth=0.45)
                axis.axhline(start + 3, color="white", linewidth=0.45)
            axis.set(xlim=(0, 15), ylim=(29, 0), aspect="equal", xlabel="Round")
            axis.set_title(data.DISPLAY_NAMES[model], pad=5)
            axis.set_xticks(np.arange(0, 15, 2) + 0.5, labels=[str(x) for x in range(0, 15, 2)])
            axis.set_yticks([start+1.5 for start in starts.values()], labels=list(starts))
            axis.tick_params(which="both", length=0, pad=2)
            for spine in axis.spines.values():
                spine.set_visible(False)
            if panel == 0:
                # One shared set of group braces keeps the two heatmaps aligned.
                for name, low, high in (("Wrong\nmajority", 0, 12), ("Tie", 13, 16),
                                        ("Correct\nmajority", 17, 29)):
                    axis.plot([-1.7, -1.9, -1.9, -1.7], [low, low, high, high],
                              color=NEUTRAL_SPINE, linewidth=0.45, clip_on=False)
                    axis.text(-5.0, (low+high)/2, name, ha="center", va="center",
                              fontsize=FONT_SIZES_PT["legend"], clip_on=False)
                figure.text(0.025, 0.28 + plot_height/2, "Initially correct agents",
                            rotation=90, ha="center", va="center", fontsize=FONT_SIZES_PT["axis_label"])
            bar_axis = figure.add_axes([left+0.025, 0.115, plot_width-0.05, 0.022])
            bar = figure.colorbar(mesh, cax=bar_axis, orientation="horizontal", ticks=(0, 5, 10))
            bar.set_label("Correct agents", fontsize=FONT_SIZES_PT["axis_label"], labelpad=2)
            bar.ax.tick_params(length=0, labelsize=FONT_SIZES_PT["colorbar_tick"], pad=1.5)
            bar.outline.set_visible(False)
        save_figure(figure, pdf, preview)
        plt.close(figure)
    if len(plotted) != 2 * 9 * 3 * 15:
        raise ValueError("heatmap must contain 54 unaveraged matched-seed trajectories")
    return plotted


def swarm_positions(axis, center, rows):
    """Deterministic horizontal beeswarm; leave every observed reward unchanged."""
    radius = 2.25 * axis.figure.dpi / 72  # Minimum center distance in display pixels.
    chosen = []
    output = []
    for row in sorted(rows, key=lambda r: (r["individual_reward"], r["replicate"])):
        cx, cy = axis.transData.transform((center, row["individual_reward"]))
        candidates = [cx]
        for px, py in chosen:
            if abs(cy-py) < radius:
                dx = math.sqrt(max(0.0, radius**2 - (cy-py)**2))
                candidates.extend((px-dx-0.02, px+dx+0.02))
        candidates.sort(key=lambda x: (abs(x-cx), x))
        selected = next(x for x in candidates if all(math.hypot(x-px, cy-py) >= radius-0.01 for px, py in chosen))
        x, _ = axis.transData.inverted().transform((selected, cy))
        if abs(x-center) > 0.195:
            raise ValueError("seed swarm overlaps a neighboring model; enlarge the figure")
        chosen.append((selected, cy))
        output.append({**row, "x": float(x)})
    return output


def render_rewards(blocks, summary, pdf, preview):
    points = []
    plotted = []
    with plt.rc_context(rc_params()):
        figure = plt.figure(figsize=(ONE_COLUMN_WIDTH_IN, 2.15))
        axis = figure.add_axes([0.15, 0.18, 0.82, 0.70])
        axis.set(xlim=(-0.55, 2.55), ylim=(0, 110), ylabel="Reward (%)")
        axis.set_xticks(range(3), labels=("Wrong\nmajority", "Tie", "Correct\nmajority"))
        axis.set_yticks(range(0, 101, 20))
        axis.set_axisbelow(True)
        axis.grid(axis="y", color=SUBTLE_GRID, linewidth=0.35)
        axis.tick_params(length=2, width=0.45, pad=2)
        for name in ("top", "right"):
            axis.spines[name].set_visible(False)
        for name in ("left", "bottom"):
            axis.spines[name].set_color(NEUTRAL_SPINE)
            axis.spines[name].set_linewidth(0.45)
        figure.canvas.draw()
        for group_index, (group, _) in enumerate(data.GROUPS):
            for model_index, model in enumerate(data.MODELS):
                family = FAMILIES[model]
                color = FAMILY_COLORS[family]
                center = group_index + (-0.20 if model_index == 0 else 0.20)
                row = next(r for r in summary if r["model"] == model and r["group"] == group)
                axis.bar(center, row["mean"], width=0.31, color=family_colormap(family)(0.30),
                         edgecolor=color, linewidth=0.50, zorder=2)
                seed_rows = [r for r in blocks if r["model"] == model and r["group"] == group]
                positions = swarm_positions(axis, center, seed_rows)
                axis.scatter([r["x"] for r in positions], [r["individual_reward"] for r in positions],
                             s=4.0, c=color, edgecolors="white", linewidths=0.20, zorder=4)
                add_error_bars(axis, [center], [row["mean"]], [row["sem"]], color="#34244B", halo=True)
                label_y = max(row["upper"], max(r["individual_reward"] for r in positions)) + 2.5
                axis.text(center, label_y, f"{row['mean']:.1f}", ha="center", va="bottom",
                          fontsize=FONT_SIZES_PT["value_annotation"])
                plotted.append({"kind": "mean", **row, "replicate": "", "seed": "", "x": center,
                                "individual_reward": row["mean"]})
                points.extend(positions)
        figure.legend([Patch(facecolor=family_colormap(FAMILIES[model])(0.30), edgecolor=FAMILY_COLORS[FAMILIES[model]], linewidth=0.5)
                       for model in data.MODELS], [data.DISPLAY_NAMES[m] for m in data.MODELS],
                      loc="upper center", bbox_to_anchor=(0.56, 0.995), ncol=2, frameon=False,
                      handlelength=1.0, handleheight=0.7, columnspacing=1.4)
        save_figure(figure, pdf, preview)
        plt.close(figure)
    fields = list(plotted[0])
    plotted.extend({key: ({"kind": "seed", **row}).get(key, "") for key in fields} for row in points)
    return plotted


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-artifact-root", type=Path, default=Path.cwd())
    parser.add_argument("--analysis-dir", type=Path, default=REPOSITORY_ROOT / "results" / data.ANALYSIS_ID)
    parser.add_argument("--figure-dir", type=Path, default=REPOSITORY_ROOT / "figures")
    args = parser.parse_args(argv)
    prepared = data.prepare(REPOSITORY_ROOT, args.baseline_artifact_root, args.analysis_dir)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    previews = args.analysis_dir / "previews"
    previews.mkdir(exist_ok=True)
    common = {
        "analysis_id": data.ANALYSIS_ID, "objective": "individual",
        "cohort_manifest": {"path": str(args.analysis_dir / "cohort-manifest.json"), "sha256": data.sha256(args.analysis_dir / "cohort-manifest.json")},
        "analysis_provenance": {"path": str(args.analysis_dir / "provenance.json"), "sha256": data.sha256(args.analysis_dir / "provenance.json")},
        "input_sha256": prepared["manifest"]["input_sha256"],
        "validated_games": len(prepared["games"]), "replicate_seeds": list(data.SEEDS),
        "models": list(data.MODELS), "family_colors": FAMILY_COLORS, "font_sizes_pt": FONT_SIZES_PT,
        "font_family": "DejaVu Serif", "width_inches": ONE_COLUMN_WIDTH_IN,
        "plotter_sha256": data.sha256(Path(__file__)),
    }
    captions = {
        DYNAMICS_STEM: "Individual-objective V2 dynamics for GPT-6 Luna (blue) and Gemma4-31B (purple). Each row is one saved game; each cell gives the number of correct participants, including the fixed correct informed source, at R0--R14. For each initial correct support 1--9, the first three baseline seeds are shown top to bottom, matched across models and starting supports and selected without reference to outcomes. Rows are grouped into wrong majority (1--4 correct), tie (5), and correct majority (6--9). Each model has its own white-to-family-color bar with the same fixed 0--10 scale. R0 is assigned, not an agent decision. These 54 illustrative trajectories are a subset of the 180 games used in the reward figure.",
        REWARDS_STEM: "Individual-objective V2 rewards for GPT-6 Luna (blue) and Gemma4-31B (purple), grouped by initially wrong majority (1--4 correct), tie (5), and correct majority (6--9). Reward is the percentage of correct uninformed agent-states over R0--R14, excluding the fixed source. Within each group, first average the fixed starting supports equally within each of ten baseline replicate seeds. Bars show the mean, thin whiskers show +/- 1 SEM across those ten seed blocks, and each colored swarm point is one seed-block mean. All 180 validated games are included (90 per model); the three groups contain 40, 10, and 40 games per model. Horizontal swarm placement is deterministic and does not change rewards. SEM is not a 95% confidence interval.",
    }
    for stem, renderer, values, height in (
        (DYNAMICS_STEM, render_dynamics, (prepared["trajectories"],), 3.15),
        (REWARDS_STEM, render_rewards, (prepared["blocks"], prepared["summary"]), 2.15),
    ):
        pdf = args.figure_dir / f"{stem}.pdf"
        rows = renderer(*values, pdf, previews / f"{stem}.png")
        csv_path = args.figure_dir / f"{stem}-plotted-data.csv"
        caption_path = args.figure_dir / f"{stem}-caption.txt"
        data.write_csv(csv_path, rows)
        caption_path.write_text(captions[stem] + "\n", encoding="utf-8")
        data.write_json(args.figure_dir / f"{stem}-provenance.json", {
            **common, "height_inches": height, "pdf": {"path": str(pdf), "sha256": data.sha256(pdf)},
            "plotted_data": {"path": str(csv_path), "sha256": data.sha256(csv_path)},
            "caption": {"path": str(caption_path), "sha256": data.sha256(caption_path)},
            **({"heatmap_replicates": list(EXAMPLE_REPLICATES), "averaged_cells": False,
                "colorbar_limits": [0, 10], "separate_colorbars": True}
               if stem == DYNAMICS_STEM else {"whiskers": "mean +/- 1 SEM", "replication_unit": "support-averaged replicate seed", "seed_blocks_per_bar": 10}),
        })
        print(f"wrote {pdf}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
