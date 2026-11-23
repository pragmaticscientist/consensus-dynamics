"""Plot one objective from validated live Gemma mixture results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from consensus_dynamics import gemma_online_mixture as design
from consensus_dynamics.storage import temporary_sibling
from scripts.analysis.analyze_gemma4_online_mixture_v1 import file_sha256, write_csv
from scripts.experiments.robustness.run_gemma4_online_mixture_v1 import atomic_json


def plot(results_dir: Path, output_pdf: Path, *, objective: str = "individual") -> Path:
    if objective not in design.PROTOCOL_IDS:
        raise ValueError("objective must be individual or collective")
    provenance_path = results_dir / "provenance.json"
    provenance = json.loads(provenance_path.read_text())
    source = results_dir / "cell-scores.csv"
    if provenance.get("analysis_id") != design.CAMPAIGN_DESIGN or (
        provenance["outputs"][source.name]["sha256"] != file_sha256(source)
    ):
        raise ValueError("cell scores do not match online analysis provenance")
    with source.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["objective"] == objective]
    actual = {(int(row["k_r"]), int(row["k_m"])) for row in rows}
    expected = {(cell.k_r, cell.k_m) for cell in design.compositions()}
    if len(rows) != 45 or actual != expected:
        raise ValueError("plot requires all 45 scheduled compositions, including missing cells")
    values = np.full((9, 9), np.nan)
    for row in rows:
        k_r, k_m = int(row["k_r"]), int(row["k_m"])
        if int(row["n_gemma"]) != 9 - k_r - k_m:
            raise ValueError("Gemma count does not match composition")
        if row["mean_gemma_score_percent"]:
            value = float(row["mean_gemma_score_percent"])
            if not np.isfinite(value) or not 0 <= value <= 100:
                raise ValueError("Gemma score outside 0--100 percent")
            values[k_m, k_r] = value
    figure, ax = plt.subplots(figsize=(8.0, 6.5))
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#ededed")
    heatmap = ax.imshow(np.ma.masked_invalid(values), origin="lower", vmin=0, vmax=100, cmap=cmap)
    for k_m in range(9):
        for k_r in range(9):
            if k_r + k_m > 8:
                ax.add_patch(plt.Rectangle((k_r - .5, k_m - .5), 1, 1, facecolor="white", edgecolor="white"))
    for row in rows:
        k_r, k_m = int(row["k_r"]), int(row["k_m"])
        value = values[k_m, k_r]
        if np.isfinite(value):
            score_label = f"{value:.1f}%" + ("*" if row["coverage"] != "complete" else "")
            color = "white" if value < 60 else "#161616"
        else:
            score_label, color = "—", "#555555"
        ax.text(k_r, k_m + .12, score_label, ha="center", va="center", fontsize=8.3, color=color)
        ax.text(k_r, k_m - .20, f"G={row['n_gemma']}", ha="center", va="center", fontsize=7.3, color=color)
    ax.set_xticks(range(9))
    ax.set_yticks(range(9))
    ax.set_xlabel(r"$k_r$ (random agents)", labelpad=9)
    ax.set_ylabel(r"$k_m$ (majority followers)", labelpad=9)
    ax.set_title(f"Gemma4-31B · {objective.title()} · Online", pad=13)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = figure.colorbar(heatmap, ax=ax, fraction=.045, pad=.12)
    bar.set_label("Gemma-restricted reward (%)", labelpad=11)
    bar.set_ticks([0, 20, 40, 60, 80, 100])
    figure.text(.5, .025,
        "Mean over five starting configurations, five games each; R0–R14.\n"
        "G = uninformed Gemma agents. * Partial coverage; — missing a starting configuration.",
        ha="center", va="bottom", fontsize=8)
    figure.subplots_adjust(left=.10, right=.87, top=.90, bottom=.15)
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_sibling(output_pdf, suffix=".pdf")
    try:
        figure.savefig(temporary, format="pdf", bbox_inches="tight", metadata={
            "CreationDate": None, "ModDate": None,
            "Creator": "consensus_dynamics", "Title": f"Gemma4-31B online mixtures: {objective}",
        })
        temporary.replace(output_pdf)
    finally:
        plt.close(figure)
        temporary.unlink(missing_ok=True)
    csv_path = output_pdf.with_name(output_pdf.stem + "-plotted-data.csv")
    write_csv(csv_path, rows)
    atomic_json(output_pdf.with_name(output_pdf.stem + "-provenance.json"), {
        "analysis_id": design.CAMPAIGN_DESIGN, "objective": objective,
        "campaign_tag": provenance["campaign_tag"], "coverage": provenance["coverage"],
        "inputs": {
            str(source.resolve()): file_sha256(source),
            str(provenance_path.resolve()): file_sha256(provenance_path),
        },
        "plot_source_sha256": file_sha256(Path(__file__)),
        "outputs": {str(path.resolve()): file_sha256(path) for path in (output_pdf, csv_path)},
    })
    return output_pdf


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-pdf", type=Path, required=True)
    parser.add_argument("--objective", choices=("individual", "collective"), default="individual")
    args = parser.parse_args(argv)
    print(plot(args.results_dir, args.output_pdf, objective=args.objective))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
