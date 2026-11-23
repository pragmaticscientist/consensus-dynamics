"""Publication typography and model-family colors from the approved clue barplot."""

from __future__ import annotations

from matplotlib.colors import LinearSegmentedColormap, to_hex

ONE_COLUMN_WIDTH_IN = 3.40
REFERENCE_HEIGHT_IN = 2.15
FONT_FAMILY = "DejaVu Serif"
FONT_SIZES_PT = {
    "panel_title": 7.2,
    "axis_label": 6.2,
    "x_tick": 5.7,
    "y_tick": 5.5,
    "colorbar_tick": 5.5,
    "value_annotation": 5.7,
    "legend": 5.8,
}
FAMILY_COLORS = {"gemma": "#3F007D", "luna": "#2166AC"}
CONDITION_SAMPLE_POINTS = (0.46, 0.72, 0.96)
NEUTRAL_SPINE = "#9D94A7"
SUBTLE_GRID = "#E6E1EA"


def rc_params() -> dict[str, object]:
    """Return local rc-context defaults; never change another plot's global style."""
    return {
        "font.family": "serif",
        "font.serif": [FONT_FAMILY],
        "mathtext.fontset": "dejavuserif",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.titlesize": FONT_SIZES_PT["panel_title"],
        "axes.titleweight": "normal",
        "axes.labelsize": FONT_SIZES_PT["axis_label"],
        "xtick.labelsize": FONT_SIZES_PT["x_tick"],
        "ytick.labelsize": FONT_SIZES_PT["y_tick"],
        "legend.fontsize": FONT_SIZES_PT["legend"],
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.bbox": None,
    }


def family_colormap(family: str) -> LinearSegmentedColormap:
    """Return the white-to-family-color sequential reward palette."""
    return LinearSegmentedColormap.from_list(
        f"white_to_{family}", ("#FFFFFF", FAMILY_COLORS[family])
    )


def condition_colors(family: str) -> tuple[str, ...]:
    cmap = family_colormap(family)
    return tuple(to_hex(cmap(point)).upper() for point in CONDITION_SAMPLE_POINTS)
