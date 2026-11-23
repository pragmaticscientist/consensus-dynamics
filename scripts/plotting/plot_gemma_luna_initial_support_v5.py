"""Square individual-reward plot with larger points and verified publication text sizes."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.lines import Line2D

from consensus_dynamics.paths import REPOSITORY_ROOT
from scripts.analysis import analyze_gemma_luna_initial_support_v1 as data
from scripts.plotting.plot_gemma_luna_initial_support_v1 import FAMILIES
from scripts.plotting.plot_gemma_luna_initial_support_v3 import load_inputs
from scripts.plotting.publication_style import (
    FAMILY_COLORS, FONT_SIZES_PT, NEUTRAL_SPINE, ONE_COLUMN_WIDTH_IN,
    SUBTLE_GRID, rc_params,
)
from scripts.plotting.publication_uncertainty import ERROR_BAR_STYLE, add_error_bars


STEM = "gemma-luna-v2-individual-starting-groups-v5"
AXES_RECT = (0.18, 0.22, 0.75, 0.75)
POINT_STYLE = {
    "seed_area_points_squared": 6.25,
    "seed_diameter_points": 2.50,
    "mean_diameter_points": 4.00,
    "minimum_seed_center_distance_points": 2.80,
    "maximum_horizontal_offset": 0.22,
}
LARGE_ERROR_BAR_STYLE = {
    **ERROR_BAR_STYLE,
    "linewidth_points": 1.0,
    "capsize_points": 3.0,
    "capthick_points": 1.0,
    "halo_linewidth_points": 1.75,
}


def larger_whiskers(axis, center, mean, sem, color):
    """Enlarge this figure's strokes and caps without changing shared defaults."""
    container = add_error_bars(axis, [center], [mean], [sem], color=color)
    for cap in container.lines[1]:
        cap.set_markersize(2 * LARGE_ERROR_BAR_STYLE["capsize_points"])
        cap.set_markeredgewidth(LARGE_ERROR_BAR_STYLE["capthick_points"])
    for bar in container.lines[2]:
        bar.set_linewidth(LARGE_ERROR_BAR_STYLE["linewidth_points"])
    for artist in (*container.lines[1], *container.lines[2]):
        artist.set_path_effects([
            patheffects.Stroke(linewidth=LARGE_ERROR_BAR_STYLE["halo_linewidth_points"], foreground="white"),
            patheffects.Normal(),
        ])
    return container


def swarm_positions(axis, center, rows):
    """Pack enlarged points horizontally, preserving all observed rewards."""
    radius = POINT_STYLE["minimum_seed_center_distance_points"] * axis.figure.dpi / 72
    chosen, packed = [], []
    for row in sorted(rows, key=lambda r: (r["individual_reward"], r["replicate"])):
        cx, cy = axis.transData.transform((center, row["individual_reward"]))
        candidates = [cx]
        for px, py in chosen:
            if abs(cy-py) < radius:
                dx = math.sqrt(max(0.0, radius**2 - (cy-py)**2))
                candidates.extend((px-dx-0.02, px+dx+0.02))
        candidates.sort(key=lambda x: (abs(x-cx), x))
        selected = next(x for x in candidates if all(
            math.hypot(x-px, cy-py) >= radius-0.01 for px, py in chosen))
        chosen.append((selected, cy))
        packed.append((row, selected, cy))
    # Center the whole swarm, including even-sized stacks of identical rewards.
    shift = cx - (min(x for x, _ in chosen) + max(x for x, _ in chosen)) / 2
    output = []
    for row, px, py in packed:
        x, _ = axis.transData.inverted().transform((px+shift, py))
        if abs(x-center) > POINT_STYLE["maximum_horizontal_offset"]:
            raise ValueError("enlarged swarm exceeds its reserved model width")
        output.append({**row, "x": float(x)})
    return output


def render_whiskers(blocks, summary, pdf, preview):
    plotted, points = [], []
    with plt.rc_context(rc_params()):
        figure = plt.figure(figsize=(ONE_COLUMN_WIDTH_IN, ONE_COLUMN_WIDTH_IN))
        axis = figure.add_axes(AXES_RECT)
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
                center = index + (-0.24 if model_index == 0 else 0.24)
                row = next(r for r in summary if r["model"] == model and r["group"] == group)
                seed_rows = [r for r in blocks if r["model"] == model and r["group"] == group]
                positions = swarm_positions(axis, center, seed_rows)
                axis.scatter([r["x"] for r in positions], [r["individual_reward"] for r in positions],
                             s=POINT_STYLE["seed_area_points_squared"], c=color, edgecolors="white", linewidths=0.20, zorder=4)
                larger_whiskers(axis, center, row["mean"], row["sem"], color)
                axis.plot(center, row["mean"], marker="D", markersize=POINT_STYLE["mean_diameter_points"], linestyle="none",
                          markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.4, zorder=7)
                label_y = max(row["upper"], max(r["individual_reward"] for r in positions)) + 2.5
                axis.text(center, label_y, f"{row['mean']:.1f}%", ha="center", va="bottom",
                          fontsize=FONT_SIZES_PT["value_annotation"], color="#222222")
                plotted.append({"kind": "mean", **row, "replicate": "", "seed": "", "x": center,
                                "individual_reward": row["mean"]})
                points.extend(positions)
        handles = [Line2D([], [], marker="D", markersize=POINT_STYLE["mean_diameter_points"], linestyle="none",
                          markerfacecolor=FAMILY_COLORS[FAMILIES[m]], markeredgecolor="white", markeredgewidth=0.4)
                   for m in data.MODELS]
        figure.legend(handles, [data.DISPLAY_NAMES[m] for m in data.MODELS], loc="lower center",
                      bbox_to_anchor=(0.555, 0.06), ncol=2, frameon=False, handlelength=1,
                      handletextpad=0.35, columnspacing=1.4, borderaxespad=0.2)
        if axis.patches:
            raise ValueError("whisker plot must not contain reward bars")
        figure.canvas.draw()
        extent = axis.get_window_extent()
        if abs(extent.width - extent.height) > 1e-8:
            raise ValueError("reward plotting axes must be square")
        text_groups = {
            "axis_label": [axis.yaxis.label],
            "x_tick": axis.get_xticklabels(), "y_tick": axis.get_yticklabels(),
            "value_annotation": list(axis.texts), "legend": figure.legends[0].get_texts(),
        }
        text_sizes = {role: sorted({label.get_fontsize() for label in labels})
                      for role, labels in text_groups.items()}
        for role, sizes in text_sizes.items():
            if sizes != [FONT_SIZES_PT[role]]:
                raise ValueError(f"publication text size mismatch for {role}: {sizes}")
        if any(label.get_fontproperties().get_name() != "DejaVu Serif"
               for labels in text_groups.values() for label in labels):
            raise ValueError("publication text must use DejaVu Serif")
        figure.savefig(pdf, format="pdf", metadata={
            "Title": pdf.stem, "Creator": "pilot-amos square reward whisker plotter v5",
            "CreationDate": None, "ModDate": None,
        })
        figure.savefig(preview, format="png", dpi=300)
        plt.close(figure)
    fields = list(plotted[0])
    plotted.extend({key: ({"kind": "seed", **r}).get(key, "") for key in fields} for r in points)
    return plotted, text_sizes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=REPOSITORY_ROOT / "results" / data.ANALYSIS_ID)
    parser.add_argument("--figure-dir", type=Path, default=REPOSITORY_ROOT / "figures")
    parser.add_argument("--output-dir", type=Path,
                        default=REPOSITORY_ROOT / "results/gemma-luna-v2-individual-square-whiskers-v5")
    args = parser.parse_args(argv)
    _, blocks, summary, manifest = load_inputs(args.source_dir)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pdf = args.figure_dir / f"{STEM}.pdf"
    csv_path = args.figure_dir / f"{STEM}-plotted-data.csv"
    caption_path = args.figure_dir / f"{STEM}-caption.txt"
    plotted, text_sizes = render_whiskers(blocks, summary, pdf, args.output_dir / "whiskers-preview.png")
    data.write_csv(csv_path, plotted)
    caption_path.write_text(
        "Individual-objective V2 rewards for GPT-6 Luna (blue) and Gemma4-31B (purple), grouped by initially wrong "
        "majority (1--4 correct), tie (5), and correct majority (6--9). Large diamonds show mean reward and capped "
        "whiskers show +/- 1 SEM across ten replicate-seed blocks; small colored circles show the individual "
        "seed-block means. Reward is the percentage of correct uninformed agent-states over R0--R14, excluding "
        "the fixed correct source. Fixed support strata are averaged equally within each seed before computing "
        "the mean and SEM. All 180 validated games are included (90 per model), with 40, 10, and 40 games per model "
        "in the three groups. The heatmaps' illustrative seed selection does not affect this plot. Horizontal "
        "swarm positions are deterministic and do not change rewards. SEM is not a 95% confidence interval. "
        "The model legend is below the plot. This square presentation uses larger points and whisker stroke thickness "
        "and cap width; its numerical intervals are unchanged.\n", encoding="utf-8")
    data.write_json(args.figure_dir / f"{STEM}-provenance.json", {
        "objective": "individual", "models": list(data.MODELS), "validated_games": 180,
        "source_directory": str(args.source_dir.resolve()),
        "source_cohort_sha256": data.sha256(args.source_dir / "cohort-manifest.json"),
        "source_input_sha256": manifest["input_sha256"],
        "source_tables": {name: data.sha256(args.source_dir / name) for name in (
            "trajectories.csv", "seed-blocks.csv", "group-summary.csv", "provenance.json")},
        "width_inches": ONE_COLUMN_WIDTH_IN, "height_inches": ONE_COLUMN_WIDTH_IN,
        "axes_rectangle": AXES_RECT, "axes_width_inches": AXES_RECT[2] * ONE_COLUMN_WIDTH_IN,
        "axes_height_inches": AXES_RECT[3] * ONE_COLUMN_WIDTH_IN,
        "font_family": "DejaVu Serif", "font_sizes_pt": FONT_SIZES_PT, "family_colors": FAMILY_COLORS,
        "reward_bars": False, "mean_marker": "diamond", "legend_location": "bottom",
        "error_bar_style": LARGE_ERROR_BAR_STYLE, "intervals_changed": False,
        "point_style": POINT_STYLE, "rendered_font_sizes_pt": text_sizes,
        "owner_requested_style_override": "square figure and axes; larger whisker strokes/caps and points",
        "whiskers": "mean +/- 1 SEM", "replication_unit": "support-averaged replicate seed",
        "seed_blocks_per_group": 10, "replicate_seeds": list(data.SEEDS),
        "plotter_sha256": data.sha256(Path(__file__)),
        "support_source_sha256": {name: data.sha256(REPOSITORY_ROOT / name) for name in (
            "scripts/plotting/plot_gemma_luna_initial_support_v1.py",
            "scripts/plotting/plot_gemma_luna_initial_support_v3.py",
            "scripts/plotting/publication_style.py", "scripts/plotting/publication_uncertainty.py",
            "scripts/analysis/analyze_gemma_luna_initial_support_v1.py")},
        "pdf": {"path": str(pdf), "sha256": data.sha256(pdf)},
        "plotted_data": {"path": str(csv_path), "sha256": data.sha256(csv_path)},
        "caption": {"path": str(caption_path), "sha256": data.sha256(caption_path)},
    })
    print(f"wrote {pdf}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
