"""Match complete panel heights, including the dynamics colorbars and reward tick labels."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.text import Text

from consensus_dynamics.paths import REPOSITORY_ROOT
from scripts.analysis import analyze_gemma_luna_initial_support_v1 as data
from scripts.plotting.plot_gemma_luna_initial_support_v1 import FAMILIES
from scripts.plotting.plot_gemma_luna_initial_support_v3 import SELECTION_RULE, load_inputs, select_examples
from scripts.plotting.plot_gemma_luna_initial_support_v5 import larger_whiskers
from scripts.plotting.publication_style import (
    FAMILY_COLORS,
    FONT_SIZES_PT,
    NEUTRAL_SPINE,
    SUBTLE_GRID,
    family_colormap,
    rc_params,
)


BUNDLE = "gemma-luna-initial-support-individual-v8"
PDF_NAME = "gemma-luna-dynamics-rewards.pdf"
SIZE = (7.0, 1.85)
FULL_NAMES = {"gpt-6-luna": "GPT-6 Luna", "gemma4-31b": "Gemma4-31B"}
START_WIDTH = 3
SUPPORTS = tuple(range(1, 10))
HEATMAP_LEFTS = (0.31, 2.13)
HEATMAP_WIDTH = 1.62
HEATMAP_BOTTOM = 0.64
HEATMAP_HEIGHT = HEATMAP_WIDTH * 15 / (9 * START_WIDTH)
REWARD_LEFTS = (4.15, 5.10, 6.05)
REWARD_WIDTH = 0.86
REWARD_BOTTOM = 0.36
REWARD_HEIGHT = HEATMAP_BOTTOM + HEATMAP_HEIGHT - REWARD_BOTTOM
REWARD_GROUPS = tuple(group for group, _ in data.GROUPS)
MODEL_TICK_LABELS = ("GPT-6\nLuna", "Gemma4-\n31B")
SWARM_MAX_OFFSET = 0.46


CAPTION = (
    r"\textbf{Population dynamics and individual reward across initial majorities.} "
    "Populations contain one fixed correct informed source and nine uninformed copies of GPT-6 Luna (blue) "
    "or Gemma4-31B (purple), pursuing individual correctness. "
    r"\textbf{A,} Each heatmap shows rounds R0--R14 on the vertical axis, increasing from bottom to top, "
    "and the number of initially correct agents (including the source) on the horizontal axis. "
    "The nine starting configurations are contiguous; supports 1--4 are wrong-majority starts, 5 is a tie, "
    "and 6--9 are correct-majority starts. Each column is one game, and each cell counts all correct participants. "
    "Within each configuration, the three columns show matched baseline replicate indices 5, 7, and 10 from left "
    "to right. These seeds were selected post hoc to illustrate Gemma's non-monotone dynamics: seeds were ranked "
    "by direction reversals in its wrong-majority trajectories, then by changing rounds at R5--R14 and by total "
    "changing rounds, with replicate index breaking ties. The same seeds are shown for both models at every "
    "configuration; these examples do not estimate how frequently such dynamics occur. Each model has its own "
    "color bar on the same 0--10 scale. "
    r"\textbf{B,} Separate plots show wrong-majority, tie, and correct-majority starts, with model names on "
    "the horizontal axes. Rewards use all 180 validated games (90 per model; ten seeds at each starting "
    "configuration), independently of panel A's selection. Reward is the percentage of correct uninformed "
    "agent-states over R0--R14, excluding the fixed source. For each seed, the fixed configurations within each "
    "majority group are averaged equally. Diamonds show the mean across ten seed blocks, whiskers show "
    r"$\pm$ one standard error of the mean (SEM), and circles show seed-block means. SEM is the sample standard "
    r"deviation of these ten means divided by $\sqrt{10}$; whiskers are not 95\% confidence intervals."
)


def add_axes(figure, left: float, bottom: float, width: float, height: float):
    return figure.add_axes([left / SIZE[0], bottom / SIZE[1], width / SIZE[0], height / SIZE[1]])


def draw_dynamics(figure, trajectories, selected):
    plotted = []
    starts = {support: (support - 1) * START_WIDTH for support in SUPPORTS}
    for panel, model in enumerate(data.MODELS):
        left = HEATMAP_LEFTS[panel]
        axis = add_axes(figure, left, HEATMAP_BOTTOM, HEATMAP_WIDTH, HEATMAP_HEIGHT)
        values = np.full((15, 27), np.nan)
        for row in trajectories:
            if row["model"] != model or row["replicate"] not in selected:
                continue
            column = starts[row["initial_correct_support"]] + selected.index(row["replicate"])
            values[row["round"], column] = row["correct_agents"]
            plotted.append({**row, "heatmap_column": column, "heatmap_row": row["round"]})
        mesh = axis.pcolormesh(
            np.arange(28),
            np.arange(16),
            np.ma.masked_invalid(values),
            cmap=family_colormap(FAMILIES[model]),
            vmin=0,
            vmax=10,
            edgecolors="white",
            linewidth=0.35,
            shading="flat",
            rasterized=False,
        )
        # All nine supports are consecutive; each support has exactly three game columns.
        for support in SUPPORTS[1:]:
            axis.axvline(starts[support], color="white", linewidth=0.55)
        axis.set(xlim=(0, 27), ylim=(0, 15), aspect="equal")
        axis.set_title(FULL_NAMES[model], pad=3)
        axis.set_xlabel("Initially correct agents", labelpad=3)
        axis.set_xticks([starts[support] + 1.5 for support in SUPPORTS], labels=[str(s) for s in SUPPORTS])
        axis.set_yticks(np.arange(0, 15, 2) + 0.5, labels=[str(n) for n in range(0, 15, 2)])
        axis.tick_params(length=0, pad=1.5)
        if panel == 0:
            axis.set_ylabel("Round", labelpad=3)
        else:
            axis.set_ylabel("")
        for spine in axis.spines.values():
            spine.set_visible(False)
        colorbar_axis = add_axes(figure, left + 0.87, 0.25, 0.65, 0.025)
        colorbar = figure.colorbar(mesh, cax=colorbar_axis, orientation="horizontal", ticks=(0, 5, 10))
        colorbar.ax.tick_params(length=0, labelsize=FONT_SIZES_PT["colorbar_tick"], pad=1.5)
        colorbar.outline.set_edgecolor(NEUTRAL_SPINE)
        colorbar.outline.set_linewidth(0.35)
        figure.text((left + 0.78) / SIZE[0], 0.2625 / SIZE[1], "Correct agents",
                    ha="right", va="center", fontsize=FONT_SIZES_PT["axis_label"])
    if len(plotted) != 810:
        raise ValueError("expected 810 cells from 54 selected, unaveraged trajectories")
    return plotted


def align_full_panel_height(figure, axis):
    """Align reward tick-label bottoms to Panel A's colorbar-tick bottoms.

    The plotting-area tops stay fixed. Renderer-measured text extents include
    the heatmap colorbars, so the complete panels occupy the same vertical space.
    """
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    reference_bottom = min(a.get_tightbbox(renderer).y0 for a in figure.axes[:4])
    reward_bottom = axis.get_tightbbox(renderer).y0
    shift = (reference_bottom - reward_bottom) / (figure.dpi * SIZE[1])
    position = axis.get_position()
    axis.set_position([position.x0, position.y0 + shift,
                       position.width, position.height - shift])


def draw_reward_facets(figure, blocks, summary):
    plotted = []
    points = []
    for facet, group in enumerate(REWARD_GROUPS):
        axis = add_axes(figure, REWARD_LEFTS[facet], REWARD_BOTTOM, REWARD_WIDTH, REWARD_HEIGHT)
        axis.set(xlim=(-0.55, 1.55), ylim=(0, 110))
        axis.set_title(group, fontsize=FONT_SIZES_PT["panel_title"], pad=4)
        axis.set_xticks((0, 1), labels=MODEL_TICK_LABELS)
        axis.set_yticks(range(0, 101, 20))
        axis.tick_params(axis="x", length=0, pad=2, labelsize=FONT_SIZES_PT["x_tick"])
        axis.tick_params(axis="y", length=2, width=0.35, pad=1.5,
                         labelsize=FONT_SIZES_PT["y_tick"], labelleft=(facet == 0))
        axis.set_axisbelow(True)
        axis.grid(axis="y", color=SUBTLE_GRID, linewidth=0.30)
        axis.set_ylabel("")
        for spine_name in ("top", "right"):
            axis.spines[spine_name].set_visible(False)
        for spine_name in ("left", "bottom"):
            axis.spines[spine_name].set_color(NEUTRAL_SPINE)
            axis.spines[spine_name].set_linewidth(0.35)

        align_full_panel_height(figure, axis)
        figure.canvas.draw()
        for model_index, model in enumerate(data.MODELS):
            color = FAMILY_COLORS[FAMILIES[model]]
            mean = next(row for row in summary if row["model"] == model and row["group"] == group)
            seed_rows = [row for row in blocks if row["model"] == model and row["group"] == group]
            packed = swarm_positions(axis, model_index, seed_rows)
            axis.scatter(
                [row["x"] for row in packed],
                [row["individual_reward"] for row in packed],
                s=6.25,
                c=color,
                edgecolors="white",
                linewidths=0.20,
                zorder=4,
            )
            larger_whiskers(axis, model_index, mean["mean"], mean["sem"], color)
            axis.plot(
                model_index,
                mean["mean"],
                marker="D",
                markersize=4.0,
                linestyle="none",
                markerfacecolor=color,
                markeredgecolor="white",
                markeredgewidth=0.4,
                zorder=7,
            )
            plotted.append({"kind": "mean", **mean, "replicate": "", "seed": "", "facet": facet,
                            "x": model_index, "individual_reward": mean["mean"]})
            for row in packed:
                points.append({**row, "facet": facet})

    fields = list(plotted[0])
    plotted.extend({key: ({"kind": "seed", **row}).get(key, "") for key in fields} for row in points)
    if len(points) != 60:
        raise ValueError("the three reward plots must show all sixty seed-block observations")
    return plotted


def swarm_positions(axis, center, rows):
    """Pack points in one model category while keeping them clear of the other."""
    radius = 2.5 * axis.figure.dpi / 72
    chosen = []
    packed = []
    for row in sorted(rows, key=lambda item: (item["individual_reward"], item["replicate"])):
        cx, cy = axis.transData.transform((center, row["individual_reward"]))
        candidates = [cx]
        for px, py in chosen:
            if abs(cy - py) < radius:
                dx = (max(0.0, radius**2 - (cy - py)**2)) ** 0.5
                candidates.extend((px - dx - 0.02, px + dx + 0.02))
        candidates.sort(key=lambda px: (abs(px - cx), px))
        selected = next(
            px for px in candidates
            if all(((px - qx)**2 + (cy - qy)**2) ** 0.5 >= radius - 0.01 for qx, qy in chosen)
        )
        chosen.append((selected, cy))
        x, _ = axis.transData.inverted().transform((selected, cy))
        if abs(x - center) > SWARM_MAX_OFFSET:
            raise ValueError(
                f"seed swarm for replicate {row['replicate']} needs offset {abs(x - center):.3f}; "
                f"maximum is {SWARM_MAX_OFFSET:.3f}"
            )
        packed.append({**row, "x": float(x)})
    return packed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=REPOSITORY_ROOT / "results" / data.ANALYSIS_ID)
    parser.add_argument("--figure-dir", type=Path, default=REPOSITORY_ROOT / "figures" / BUNDLE)
    parser.add_argument("--preview-dir", type=Path,
                        default=REPOSITORY_ROOT / "results/gemma-luna-initial-support-composite-v8")
    args = parser.parse_args(argv)

    trajectories, blocks, summary, manifest = load_inputs(args.source_dir)
    selected, ranking = select_examples(trajectories)
    if tuple(selected) != (5, 7, 10):
        raise ValueError("illustrative seed selection changed")
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    args.preview_dir.mkdir(parents=True, exist_ok=True)

    pdf = args.figure_dir / PDF_NAME
    with plt.rc_context(rc_params()):
        figure = plt.figure(figsize=SIZE)
        dynamics = draw_dynamics(figure, trajectories, selected)
        rewards = draw_reward_facets(figure, blocks, summary)
        figure.text(2.00 / SIZE[0], 1.76 / SIZE[1], "A  Dynamics", ha="center", va="center",
                    fontsize=FONT_SIZES_PT["panel_title"])
        figure.text(5.55 / SIZE[0], 1.76 / SIZE[1], "B  Individual reward (%)", ha="center", va="center",
                    fontsize=FONT_SIZES_PT["panel_title"])
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        reward_geometry = [{
            "bottom_inches": axis.get_position().y0 * SIZE[1],
            "height_inches": axis.get_position().height * SIZE[1],
            "top_inches": axis.get_position().y1 * SIZE[1],
            "content_bottom_inches": axis.get_tightbbox(renderer).y0 / figure.dpi,
        } for axis in figure.axes[4:]]
        dynamics_content_bottom = min(axis.get_tightbbox(renderer).y0 / figure.dpi
                                      for axis in figure.axes[:4])
        texts = [text for text in figure.findobj(Text) if text.get_visible() and text.get_text().strip()]
        if any(text.get_fontproperties().get_name() != "DejaVu Serif" for text in texts):
            raise ValueError("all figure text must use DejaVu Serif")
        if not all(name in [text.get_text().replace("\n", "") for text in texts]
                   for name in FULL_NAMES.values()):
            raise ValueError("full model names must appear in the heatmaps and reward facets")
        if any(text.get_text().strip() in {"Wrong majority", "Tie", "Correct majority"}
               for text in texts if text in figure.texts):
            raise ValueError("majority-group labels must not appear under the heatmaps")
        figure.savefig(pdf, format="pdf", metadata={
            "Title": "GPT-6 Luna and Gemma4-31B individual dynamics and reward",
            "Creator": __name__, "CreationDate": None, "ModDate": None,
        })
        figure.savefig(args.preview_dir / "figure-preview.png", dpi=300)
        plt.close(figure)

    data.write_csv(args.figure_dir / "dynamics-plotted-data.csv", dynamics)
    data.write_csv(args.figure_dir / "rewards-plotted-data.csv", rewards)
    data.write_csv(args.figure_dir / "seed-selection.csv", ranking)
    (args.figure_dir / ".gitattributes").write_text(
        "# Preserve copied plotted-data bytes.\n*.csv -text whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol\n",
        encoding="utf-8",
    )
    (args.figure_dir / "caption.tex").write_text("\\caption{" + CAPTION + "}\n", encoding="utf-8")
    (args.figure_dir / "figure.tex").write_text(
        "% V8: complete panel extents aligned, including colorbars and model labels.\n"
        "\\begin{minipage}{\\textwidth}\n\\captionsetup{type=figure}\n\\centering\n"
        "\\includegraphics[width=\\textwidth]{figures/" + BUNDLE + "/" + PDF_NAME + "}\n"
        "\\input{figures/" + BUNDLE + "/caption.tex}\n"
        "\\label{fig:gemma-luna-dynamics-rewards}\n\\end{minipage}\n",
        encoding="utf-8",
    )
    source_paths = (
        "scripts/plotting/plot_gemma_luna_initial_support_composite_v8.py",
        "scripts/plotting/plot_gemma_luna_initial_support_v1.py",
        "scripts/plotting/plot_gemma_luna_initial_support_v3.py",
        "scripts/plotting/plot_gemma_luna_initial_support_v5.py",
        "scripts/plotting/publication_style.py",
        "scripts/plotting/publication_uncertainty.py",
        "scripts/analysis/analyze_gemma_luna_initial_support_v1.py",
    )
    source_records = {}
    for relative in source_paths:
        source = REPOSITORY_ROOT / relative
        target = args.figure_dir / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        source_records[relative] = {"path": target.relative_to(args.figure_dir).as_posix(),
                                    "sha256": data.sha256(target)}
    provenance = {
        "analysis_id": data.ANALYSIS_ID,
        "source_repository": "https://github.com/pragmaticscientist/consensus-dynamics",
        "source_branch": subprocess.check_output(["git", "branch", "--show-current"], cwd=REPOSITORY_ROOT, text=True).strip(),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT, text=True).strip(),
        "objective": "individual",
        "models": list(data.MODELS),
        "display_names": FULL_NAMES,
        "validated_games": len(data.MODELS) * 9 * 10,
        "width_inches": SIZE[0],
        "height_inches": SIZE[1],
        "heatmap": {
            "x": "initially correct agents (including the fixed source)",
            "y": "round, R0 bottom and R14 top",
            "supports": list(SUPPORTS),
            "three_columns_per_support": True,
            "support_gaps": [],
            "colorbar_limits": [0, 10],
            "separate_colorbars": True,
            "colorbar_width_inches": 0.65,
            "colorbar_height_inches": 0.025,
            "colorbar_label_layout": "inline left of each short horizontal colorbar",
            "cell_size_inches": HEATMAP_WIDTH / 27,
            "axes_bottom_inches": HEATMAP_BOTTOM,
            "axes_height_inches": HEATMAP_HEIGHT,
            "averaged_cells": False,
            "selected_replicates": list(selected),
            "selection_rule": SELECTION_RULE,
        },
        "reward_facets": {
            "groups": list(REWARD_GROUPS),
            "x_axis_model_labels": [FULL_NAMES[model] for model in data.MODELS],
            "all_seed_block_means_shown": True,
            "summary": "mean +/- 1 SEM across ten support-averaged replicate-seed blocks",
            "reward_bars": False,
            "axes_width_inches": REWARD_WIDTH,
            "geometry": reward_geometry,
            "alignment": "plot tops and full content bottoms, including Panel A colorbars",
            "dynamics_content_bottom_inches": dynamics_content_bottom,
        },
        "font_family": "DejaVu Serif",
        "font_sizes_pt": FONT_SIZES_PT,
        "family_colors": FAMILY_COLORS,
        "source_directory": str(args.source_dir.resolve()),
        "source_input_sha256": manifest["input_sha256"],
        "source_cohort_sha256": data.sha256(args.source_dir / "cohort-manifest.json"),
        "source_tables": {name: data.sha256(args.source_dir / name) for name in (
            "trajectories.csv", "seed-blocks.csv", "group-summary.csv", "provenance.json")},
        "bundled_source": source_records,
        "plotter_sha256": data.sha256(Path(__file__)),
        "support_source_sha256": {name: data.sha256(REPOSITORY_ROOT / name) for name in (
            "scripts/plotting/plot_gemma_luna_initial_support_v1.py",
            "scripts/plotting/plot_gemma_luna_initial_support_v3.py",
            "scripts/plotting/plot_gemma_luna_initial_support_v5.py",
            "scripts/plotting/publication_style.py",
            "scripts/plotting/publication_uncertainty.py",
            "scripts/analysis/analyze_gemma_luna_initial_support_v1.py")},
        "pdf": {"path": str(pdf), "sha256": data.sha256(pdf)},
        "plotted_data": {
            "dynamics": data.sha256(args.figure_dir / "dynamics-plotted-data.csv"),
            "rewards": data.sha256(args.figure_dir / "rewards-plotted-data.csv"),
            "seed_selection": data.sha256(args.figure_dir / "seed-selection.csv"),
        },
        "caption": data.sha256(args.figure_dir / "caption.tex"),
    }
    data.write_json(args.figure_dir / "provenance.json", provenance)
    (args.figure_dir / "README.md").write_text(
        "# GPT-6 Luna and Gemma4-31B initial-support dynamics\n\n"
        "This V8 figure retains the three illustrative matched baseline seeds (5, 7, 10) and the full "
        "180-game reward analysis. The heatmaps show all nine initial supports consecutively, with no blank "
        "majority-boundary columns. Each heatmap labels its x axis as initially correct agents. The reward "
        "summary is split into wrong-majority, tie, and correct-majority facets; model names label each "
        "facet's x axis. Short, thin colorbars retain their inline labels. The reward axes extend downward so their model labels align with the bottom of the dynamics colorbar tick labels. The plotting-area tops stay at 1.54 inches; complete panel heights include labels and colorbars. "
        "Heatmap cells, text sizes, markers and whisker strokes retain their original physical sizes. "
        "The PDF is 7.00 by 1.85 inches. Source data and seed selection are included here.\n\n"
        "No games, model calls, fits, or simulations were run to make this presentation update.\n\n"
        "Plotter: `scripts/plotting/plot_gemma_luna_initial_support_composite_v8.py`. Exact source copies "
        "and SHA-256 values are recorded in `provenance.json`.\n",
        encoding="utf-8",
    )
    print(pdf, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
