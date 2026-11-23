"""Plot live and fitted Gemma mixture scores side by side at one-column size (v7)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from consensus_dynamics.paths import REPOSITORY_ROOT


ANALYSIS_ID = "gemma4_online_vs_fitted_policy_mixture_individual_v7"
ONLINE_DIR = (
    REPOSITORY_ROOT
    / "results"
    / "gemma4_online_policy_mixture_v1"
    / "v1-h100-r1"
)
ONLINE_CSV = ONLINE_DIR / "cell-scores.csv"
ONLINE_PROVENANCE = ONLINE_DIR / "provenance.json"
FITTED_CSV = (
    REPOSITORY_ROOT
    / "figures"
    / "gemma4-31b-individual-fitted-policy-mixture-heatmap-plotted-data.csv"
)
FITTED_PROVENANCE = (
    REPOSITORY_ROOT
    / "figures"
    / "gemma4-31b-individual-fitted-policy-mixture-heatmap-provenance.json"
)
DEFAULT_OUTPUT = (
    REPOSITORY_ROOT
    / "figures"
    / "gemma4-31b-online-vs-fitted-policy-individual-mixture-v7.pdf"
)
COUNTS = tuple(range(9))
EXPECTED_CELLS = {
    (k_r, k_m)
    for k_r in COUNTS
    for k_m in COUNTS
    if k_r + k_m <= 8
}


class PlotError(RuntimeError):
    """Raised when an input artifact is incomplete or fails provenance checks."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_inputs() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    online_manifest = read_json(ONLINE_PROVENANCE)
    fitted_manifest = read_json(FITTED_PROVENANCE)
    if online_manifest.get("analysis_id") != "gemma4_online_policy_mixture_v1":
        raise PlotError("online provenance identifies a different campaign")
    if online_manifest.get("outputs", {}).get(ONLINE_CSV.name, {}).get("sha256") != sha256(ONLINE_CSV):
        raise PlotError("online cell scores do not match their campaign provenance")
    if fitted_manifest.get("analysis_id") != "gemma4-31b-fitted-policy-mixture-v2":
        raise PlotError("fitted-policy provenance identifies a different simulation")
    fitted_data = fitted_manifest.get("plotted_data", {})
    if fitted_data.get("sha256") != sha256(FITTED_CSV):
        raise PlotError("fitted-policy plotted data do not match figure provenance")

    online_rows = {
        (int(row["k_r"]), int(row["k_m"])): row
        for row in read_rows(ONLINE_CSV)
        if row["objective"] == "individual"
    }
    fitted_rows = {
        (int(row["k_r"]), int(row["k_m"])): row
        for row in read_rows(FITTED_CSV)
        if row["objective"] == "individual"
    }
    if set(online_rows) != EXPECTED_CELLS or set(fitted_rows) != EXPECTED_CELLS:
        raise PlotError("both inputs must contain the full 45-cell individual grid")

    rows: list[dict[str, Any]] = []
    for k_r, k_m in sorted(EXPECTED_CELLS):
        online = online_rows[(k_r, k_m)]
        fitted = fitted_rows[(k_r, k_m)]
        gemma_n = 9 - k_r - k_m
        if int(online["n_gemma"]) != gemma_n or int(fitted["n_gemma"]) != gemma_n:
            raise PlotError(f"Gemma count does not match mixture ({k_r}, {k_m})")
        if online["coverage"] != "complete" or int(online["valid_games"]) != 25:
            raise PlotError(f"online mixture ({k_r}, {k_m}) is not fully validated")
        if int(fitted["total_rollouts"]) != 25000:
            raise PlotError(f"fitted mixture ({k_r}, {k_m}) does not have 25,000 rollouts")
        online_score = float(online["mean_gemma_score_percent"])
        fitted_score = float(fitted["mean_gemma_score_percent"])
        if not all(np.isfinite(value) and 0 <= value <= 100 for value in (online_score, fitted_score)):
            raise PlotError(f"score outside 0--100 percent in mixture ({k_r}, {k_m})")
        rows.append(
            {
                "objective": "individual",
                "k_r": k_r,
                "k_m": k_m,
                "n_gemma": gemma_n,
                "online_score_percent": online_score,
                "online_games": int(online["valid_games"]),
                "fitted_score_percent": fitted_score,
                "fitted_rollouts": int(fitted["total_rollouts"]),
            }
        )
    return rows, {"online": online_manifest, "fitted": fitted_manifest}


def observed_score_range(rows: Sequence[dict[str, Any]]) -> tuple[float, float]:
    scores = [
        row[key]
        for row in rows
        for key in ("online_score_percent", "fitted_score_percent")
    ]
    if not scores:
        raise PlotError("cannot plot an empty score grid")
    return min(scores), max(scores)


def render(rows: list[dict[str, Any]], output_pdf: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(3.42, 2.9), sharey=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "white_to_deep_purple", ("#FFFFFF", "#3F007D")
    )
    cmap.set_bad("#eeeeee")
    score_min, score_max = 0.0, 60.0
    colorbar_ticks = np.arange(0, 61, 10)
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
            np.ma.masked_invalid(values),
            origin="lower",
            interpolation="none",
            aspect="equal",
            cmap=cmap,
            vmin=score_min,
            vmax=score_max,
        )
        for k_m in COUNTS:
            for k_r in COUNTS:
                if k_r + k_m > 8:
                    ax.add_patch(
                        plt.Rectangle(
                            (k_r - 0.5, k_m - 0.5),
                            1,
                            1,
                            facecolor="white",
                            edgecolor="white",
                        )
                    )
        ax.set_title(title, fontsize=7.5, fontweight="bold", pad=4)
        ax.set_xlabel(r"$k_r$", fontsize=8.5, labelpad=2)
        if panel_index == 0:
            ax.set_ylabel(r"$k_m$", fontsize=8.5, labelpad=2)
        ax.set_xticks(COUNTS, labels=[str(value) for value in COUNTS])
        ax.set_yticks(COUNTS, labels=[str(value) for value in COUNTS])
        ax.set_xticks(np.arange(-0.5, 9, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 9, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.5)
        ax.tick_params(axis="both", which="major", length=0, labelsize=7.2, pad=1)
        if panel_index == 1:
            ax.tick_params(axis="y", which="major", labelleft=False)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.set_xlim(-0.5, 8.5)
        ax.set_ylim(-0.5, 8.5)
        for spine in ax.spines.values():
            spine.set_visible(False)

    figure.subplots_adjust(left=0.14, right=0.99, bottom=0.27, top=0.86, wspace=0.18)
    colorbar_axis = figure.add_axes([0.23, 0.19, 0.70, 0.022])
    colorbar = figure.colorbar(
        image,
        cax=colorbar_axis,
        orientation="horizontal",
        ticks=colorbar_ticks,
    )
    colorbar.set_label("Gemma-restricted reward (%)", fontsize=7.5, labelpad=2)
    colorbar.ax.tick_params(labelsize=7.2, length=0, pad=1)
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_pdf,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.04,
        metadata={
            "Title": "Live and fitted Gemma mixture score heatmaps",
            "Creator": "pilot-amos Gemma4 online-vs-fitted mixture plotter v7",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(figure)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "objective",
        "k_r",
        "k_m",
        "n_gemma",
        "online_score_percent",
        "online_games",
        "fitted_score_percent",
        "fitted_rollouts",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(output_pdf: Path = DEFAULT_OUTPUT) -> Path:
    output_pdf = output_pdf.resolve()
    if not output_pdf.is_relative_to(REPOSITORY_ROOT.resolve()):
        raise PlotError("PDF output must be inside the repository")
    plotted_csv = output_pdf.with_name(f"{output_pdf.stem}-plotted-data.csv")
    provenance_path = output_pdf.with_name(f"{output_pdf.stem}-provenance.json")
    if any(path.exists() for path in (output_pdf, plotted_csv, provenance_path)):
        raise FileExistsError(f"refusing to overwrite existing figure outputs for {output_pdf}")

    rows, manifests = load_inputs()
    observed_min, observed_max = observed_score_range(rows)
    render(rows, output_pdf)
    write_csv(plotted_csv, rows)
    provenance = {
        "analysis_id": ANALYSIS_ID,
        "objective": "individual",
        "panel_order": ["live_gemma4_31b", "fitted_policy_rollouts"],
        "panel_layout": "horizontal_side_by_side_at_one_column_width",
        "figure_size_inches": [3.42, 2.9],
        "colorbar_position_figure_coordinates": [0.23, 0.19, 0.70, 0.022],
        "font_sizes_points": {
            "axis_tick_labels": 7.2,
            "axis_labels": 8.5,
            "panel_titles": 7.5,
        },
        "axis_labels": {
            "x": r"$k_r$",
            "y": r"$k_m$",
        },
        "cell_labels": "none; Gemma-only score is encoded by cell color; G is derivable as 9 - k_r - k_m",
        "score_definition": "100/(15*G) times correct Gemma-agent states across R0-R14, averaged equally over initial supports 1..5",
        "color_scale": {
            "minimum": 0,
            "maximum": 60,
            "observed_data_minimum": observed_min,
            "observed_data_maximum": observed_max,
            "palette": ["#FFFFFF", "#3F007D"],
            "ticks": [0, 10, 20, 30, 40, 50, 60],
        },
        "online_games_per_cell": 25,
        "fitted_rollouts_per_cell": 25000,
        "inputs": {
            "online_cell_scores": {
                "path": ONLINE_CSV.relative_to(REPOSITORY_ROOT).as_posix(),
                "sha256": sha256(ONLINE_CSV),
            },
            "online_provenance": {
                "path": ONLINE_PROVENANCE.relative_to(REPOSITORY_ROOT).as_posix(),
                "sha256": sha256(ONLINE_PROVENANCE),
            },
            "fitted_plotted_data": {
                "path": FITTED_CSV.relative_to(REPOSITORY_ROOT).as_posix(),
                "sha256": sha256(FITTED_CSV),
            },
            "fitted_figure_provenance": {
                "path": FITTED_PROVENANCE.relative_to(REPOSITORY_ROOT).as_posix(),
                "sha256": sha256(FITTED_PROVENANCE),
            },
        },
        "input_campaigns": {
            "online": manifests["online"]["definition"]["campaign_id"],
            "fitted": manifests["fitted"]["analysis_id"],
        },
        "plot_source": {
            "path": Path(__file__).resolve().relative_to(REPOSITORY_ROOT.resolve()).as_posix(),
            "sha256": sha256(Path(__file__).resolve()),
        },
        "outputs": {
            "pdf": {"path": output_pdf.relative_to(REPOSITORY_ROOT).as_posix(), "sha256": sha256(output_pdf)},
            "plotted_data": {"path": plotted_csv.relative_to(REPOSITORY_ROOT).as_posix(), "sha256": sha256(plotted_csv)},
        },
    }
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output_pdf


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-pdf", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    print(run(args.output_pdf))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
