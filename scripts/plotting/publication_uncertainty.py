"""Visible, thin whiskers for publication plots of estimated means."""

from __future__ import annotations

from matplotlib import patheffects

ERROR_BAR_STYLE = {
    "definition": "mean +/- 1 standard error of the mean (SEM)",
    "replication_unit": "independent replicate seed; average fixed support strata within each seed first",
    "linewidth_points": 0.50,
    "capsize_points": 1.25,
    "capthick_points": 0.50,
    "clip_on": True,
}


def add_error_bars(axis, x, means, sem, *, color: str, halo: bool = False):
    """Add whiskers without replacing the plotted means, lines, or fill colors."""
    container = axis.errorbar(x, means, yerr=sem, fmt="none", ecolor=color,
                              elinewidth=ERROR_BAR_STYLE["linewidth_points"],
                              capsize=ERROR_BAR_STYLE["capsize_points"],
                              capthick=ERROR_BAR_STYLE["capthick_points"],
                              clip_on=ERROR_BAR_STYLE["clip_on"], zorder=6)
    if halo:
        effects = [patheffects.Stroke(linewidth=1.15, foreground="white"), patheffects.Normal()]
        for artist in (*container.lines[1], *container.lines[2]):
            artist.set_path_effects(effects)
    return container
