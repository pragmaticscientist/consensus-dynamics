"""Restyle the frozen live/fitted Gemma heatmap using approved barplot typography."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from consensus_dynamics.paths import REPOSITORY_ROOT
from scripts.plotting import plot_gemma4_online_vs_fitted_policy_mixture_v7 as previous
from scripts.plotting import publication_style as style

ANALYSIS_ID = "gemma4_online_vs_fitted_policy_mixture_individual_v8"
DEFAULT_OUTPUT = REPOSITORY_ROOT / "figures/gemma4-31b-online-vs-fitted-policy-individual-mixture-v8.pdf"
REFERENCE_PLOT = REPOSITORY_ROOT / "figures/gemma4-31b-prompt-clue-scores-v2-v5-v4.pdf"
REFERENCE_SOURCE = REPOSITORY_ROOT / "scripts/plotting/plot_gemma4_prompt_clue_scores_v1.py"
PREVIOUS_CSV = previous.DEFAULT_OUTPUT.with_name(f"{previous.DEFAULT_OUTPUT.stem}-plotted-data.csv")
FIGURE_SIZE_IN = (style.ONE_COLUMN_WIDTH_IN, style.REFERENCE_HEIGHT_IN)
COLORBAR_POSITION = (0.18, 0.12, 0.76, 0.028)


def render(rows: list[dict[str, Any]], output_pdf: Path) -> None:
    with matplotlib.rc_context(style.rc_params()):
        figure, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE_IN, sharey=True)
        try:
            cmap = style.family_colormap("gemma")
            cmap.set_bad("white")
            panels = (
                (axes[0], "online_score_percent", "Live Gemma4-31B"),
                (axes[1], "fitted_score_percent", "Fitted policy"),
            )
            image = None
            for panel_index, (ax, score_key, title) in enumerate(panels):
                values = np.full((9, 9), np.nan, dtype=float)
                for row in rows:
                    values[row["k_m"], row["k_r"]] = row[score_key]
                image = ax.imshow(
                    np.ma.masked_invalid(values), origin="lower",
                    interpolation="none", aspect="equal", cmap=cmap,
                    vmin=0, vmax=60,
                )
                for k_m in previous.COUNTS:
                    for k_r in previous.COUNTS:
                        if k_r + k_m > 8:
                            ax.add_patch(plt.Rectangle(
                                (k_r - 0.5, k_m - 0.5), 1, 1,
                                facecolor="white", edgecolor="white",
                            ))
                ax.set_title(title, fontsize=style.FONT_SIZES_PT["panel_title"],
                             fontweight="normal", pad=4)
                ax.set_xlabel(r"$k_r$", labelpad=3)
                if panel_index == 0:
                    ax.set_ylabel(r"$k_m$", labelpad=3)
                ax.set_xticks(previous.COUNTS)
                ax.set_yticks(previous.COUNTS)
                ax.set_xticks(np.arange(-0.5, 9, 1), minor=True)
                ax.set_yticks(np.arange(-0.5, 9, 1), minor=True)
                ax.grid(which="minor", color="white", linewidth=0.5)
                ax.tick_params(axis="both", which="major", length=0, pad=1)
                if panel_index == 1:
                    ax.tick_params(axis="y", which="major", labelleft=False)
                ax.tick_params(which="minor", bottom=False, left=False)
                ax.set_xlim(-0.5, 8.5)
                ax.set_ylim(-0.5, 8.5)
                for spine in ax.spines.values():
                    spine.set_visible(False)

            figure.subplots_adjust(left=0.11, right=0.99, bottom=0.27,
                                   top=0.90, wspace=0.18)
            colorbar_axis = figure.add_axes(COLORBAR_POSITION)
            colorbar = figure.colorbar(image, cax=colorbar_axis,
                                       orientation="horizontal",
                                       ticks=np.arange(0, 61, 10))
            colorbar.set_label("Reward (%)", fontsize=style.FONT_SIZES_PT["axis_label"],
                               labelpad=3)
            colorbar.ax.tick_params(labelsize=style.FONT_SIZES_PT["colorbar_tick"],
                                    length=0, pad=1)
            colorbar.outline.set_edgecolor(style.NEUTRAL_SPINE)
            colorbar.outline.set_linewidth(0.5)
            output_pdf.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(output_pdf, format="pdf", metadata={
                "Title": "Live and fitted Gemma mixture score heatmaps",
                "Creator": "pilot-amos Gemma4 online-vs-fitted mixture plotter v8",
                "CreationDate": None, "ModDate": None,
            })
        finally:
            plt.close(figure)


def file_record(path: Path) -> dict[str, str]:
    return {"path": path.resolve().relative_to(REPOSITORY_ROOT.resolve()).as_posix(),
            "sha256": previous.sha256(path)}


def run(output_pdf: Path = DEFAULT_OUTPUT) -> Path:
    output_pdf = output_pdf.resolve()
    if not output_pdf.is_relative_to(REPOSITORY_ROOT.resolve()):
        raise previous.PlotError("PDF output must be inside the repository")
    plotted_csv = output_pdf.with_name(f"{output_pdf.stem}-plotted-data.csv")
    provenance_path = output_pdf.with_name(f"{output_pdf.stem}-provenance.json")
    if any(path.exists() for path in (output_pdf, plotted_csv, provenance_path)):
        raise FileExistsError(f"refusing to overwrite existing figure outputs for {output_pdf}")
    rows, manifests = previous.load_inputs()
    observed_min, observed_max = previous.observed_score_range(rows)
    previous.write_csv(plotted_csv, rows)
    if plotted_csv.read_bytes() != PREVIOUS_CSV.read_bytes():
        plotted_csv.unlink()
        raise previous.PlotError("style-only revision must preserve the v7 CSV byte for byte")
    render(rows, output_pdf)
    provenance = {
        "analysis_id": ANALYSIS_ID,
        "objective": "individual",
        "panel_order": ["live_gemma4_31b", "fitted_policy_rollouts"],
        "panel_layout": "horizontal_side_by_side_at_one_column_width",
        "figure_size_inches": list(FIGURE_SIZE_IN),
        "save_with_tight_bounding_box": False,
        "font_family": style.FONT_FAMILY,
        "math_fontset": "dejavuserif",
        "pdf_fonttype": 42,
        "font_sizes_points": style.FONT_SIZES_PT,
        "panel_title_weight": "normal",
        "overall_title": False,
        "footer": False,
        "colorbar_position_figure_coordinates": list(COLORBAR_POSITION),
        "colorbar_label": "Reward (%)",
        "axis_labels": {"x": r"$k_r$", "y": r"$k_m$"},
        "cell_labels": "none; score is encoded by color; G = 9 - k_r - k_m",
        "score_definition": "100/(15*G) times correct Gemma-agent states across R0-R14, averaged equally over initial supports 1..5",
        "style_only_revision": True,
        "plotted_data_byte_identical_to_v7": True,
        "color_scale": {
            "minimum": 0, "maximum": 60,
            "observed_data_minimum": observed_min,
            "observed_data_maximum": observed_max,
            "palette": ["#FFFFFF", style.FAMILY_COLORS["gemma"]],
            "ticks": list(range(0, 61, 10)),
        },
        "model_family_colors": style.FAMILY_COLORS,
        "online_games_per_cell": 25,
        "fitted_rollouts_per_cell": 25000,
        "composition_cells": len(rows),
        "inputs": {
            "online_cell_scores": file_record(previous.ONLINE_CSV),
            "online_provenance": file_record(previous.ONLINE_PROVENANCE),
            "fitted_plotted_data": file_record(previous.FITTED_CSV),
            "fitted_figure_provenance": file_record(previous.FITTED_PROVENANCE),
            "previous_v7_plotted_data": file_record(PREVIOUS_CSV),
        },
        "input_campaigns": {
            "online": manifests["online"]["definition"]["campaign_id"],
            "fitted": manifests["fitted"]["analysis_id"],
        },
        "typography_reference": {"pdf": file_record(REFERENCE_PLOT),
                                 "source": file_record(REFERENCE_SOURCE)},
        "plot_source": file_record(Path(__file__)),
        "style_source": file_record(Path(style.__file__)),
        "input_reader_source": file_record(Path(previous.__file__)),
        "outputs": {"pdf": file_record(output_pdf),
                    "plotted_data": file_record(plotted_csv)},
    }
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n",
                               encoding="utf-8")
    return output_pdf


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-pdf", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    print(run(args.output_pdf))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
