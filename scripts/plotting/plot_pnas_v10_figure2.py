"""Render the focal-position cumulative correctness curves for V10 Figure 2."""

import matplotlib
from matplotlib.figure import Figure

from scripts.plotting import publication_style as style
from scripts.plotting.publication_uncertainty import add_error_bars


SERIES = (
    ("seat_baseline", "Gemma4-31B", style.FAMILY_COLORS["gemma"]),
    ("follower", "Majority follower", "#8A3FC7"),
)


def render(rows, output):
    with matplotlib.rc_context(style.rc_params()):
        figure = Figure(figsize=(2.15, 1.62))
        axis = figure.add_axes((.19, .32, .77, .64))
        for key, label, color in SERIES:
            samples = [row for row in rows if row["series"] == key]
            rounds = [row["round"] for row in samples]
            means = [row["mean_percent"] for row in samples]
            sems = [row["sem_percent"] for row in samples]
            axis.plot(rounds, means, color=color, lw=.70, marker="o", markersize=1.8,
                      markevery=7, label=label, zorder=3)
            add_error_bars(axis, rounds, means, sems, color=color, halo=True)
        axis.set(xlim=(.65, 15.35), ylim=(0, 45), xlabel="Round", ylabel="CC (%)",
                 xticks=(1, 5, 10, 15), yticks=(0, 20, 40))
        axis.grid(axis="y", color=style.SUBTLE_GRID, linewidth=.30)
        axis.set_axisbelow(True)
        axis.tick_params(length=1.8, width=.35, pad=2)
        axis.xaxis.labelpad = axis.yaxis.labelpad = 3
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            axis.spines[side].set_color(style.NEUTRAL_SPINE)
            axis.spines[side].set_linewidth(.35)
        figure.legend(*axis.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.575, .045),
                      ncol=2, frameon=False, handlelength=1.3, handletextpad=.4, columnspacing=1.4,
                      borderaxespad=0)
        figure.savefig(output, metadata={"CreationDate": None, "ModDate": None})
