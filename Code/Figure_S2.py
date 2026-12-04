

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter


# ============================================================
# 1. INPUT / OUTPUT
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]
WORKBOOK = BASE_DIR / "Data" / "Figure_S2_Data.xlsx"
SHEET = "Table3_Associations"
OUT_DIR = BASE_DIR / "figure_outputs"
STEM = "Figure_S2_Sensitivity_Robustness"
DPI = 600

if not WORKBOOK.is_file():
    raise FileNotFoundError(f"Workbook not found:\n{WORKBOOK}")

OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. FIGURE SETTINGS
#    Future adjustments: font sizes, gaps and colours are all here.
# ============================================================

FIG_WIDTH = 11.8           # inches
FIG_HEIGHT = 6.65

FONT = {
    "legend": 12.0,
    "letter": 14.0,
    "title": 15.0,
    "predictor": 13.0,
    "xtick": 11.5,
    "xlabel": 14.0,
    "rho": 11.2,
    "note": 11.1,
}

# Physical gaps in points (72 points = 1 inch).
GAP = {
    "outside": 7,
    "legend_to_header": 8,
    "between_panels": 16,
    "ticks_to_xlabel": 4,
    "xlabel_to_note": 5,
}

C = {
    "ink": "#203748",
    "ci": "#9DBBD0",
    "loo": "#196A99",
    "excl": "#C76616",
    "nw": "#367746",
    "border": "#292929",
    "zero": "#555555",
    "note": "#000000",
}

# Same gas colours and soft row tints as Figure 4
GAS_COLOR = {"CH4": "#0072B2", "CO2": "#7B3FA0"}
GAS_BAND = {"CH4": "#EAF2FA", "CO2": "#F2ECF8"}

available = {item.name for item in font_manager.fontManager.ttflist}
family = next(
    (name for name in ("Times New Roman", "Liberation Serif", "DejaVu Serif")
     if name in available),
    "serif",
)

style = {
    "font.family": family,
    "font.size": 12,
    "axes.unicode_minus": True,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}


# ============================================================
# 3. READ ONLY THE FIGURE S2 TABLE
# ============================================================

RHO = "Spearman ρ"
CI_LO = "Bootstrap 95% CI low"
CI_HI = "Bootstrap 95% CI high"
LOO_LO = "LOO min"
LOO_HI = "LOO max"
EXCL = "ρ excl. Plot 1"
NW = "ρ within NW (n = 11)"
Q = "BH q"

NUMERIC = [RHO, CI_LO, CI_HI, LOO_LO, LOO_HI, EXCL, NW, Q]

ORDER = [
    "Salinity",
    "Moisture",
    "Organic P",
    "Reactive P",
    "Soil temperature",
    "Total carbon",
    "Tide t0",
]
DISPLAY = ["Tide t₀" if name == "Tide t0" else name for name in ORDER]


def read_associations():
    raw = pd.read_excel(WORKBOOK, sheet_name=SHEET, header=None)

    # The sheet contains title/provenance rows before its real header.
    header_rows = [
        i for i, row in raw.iterrows()
        if {"Gas", "Predictor", RHO}.issubset(
            {str(v).strip() for v in row.dropna()}
        )
    ]
    if len(header_rows) != 1:
        raise ValueError(f"Could not identify a unique header in '{SHEET}'.")

    h = header_rows[0]
    df = raw.iloc[h + 1:].copy()
    df.columns = [str(v).strip() for v in raw.iloc[h]]

    required = ["Gas", "Predictor", *NUMERIC]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df[required].copy()
    df["Gas"] = df["Gas"].astype(str).str.strip().str.upper()
    df["Predictor"] = (
        df["Predictor"].astype(str).str.strip().replace({"Tide t₀": "Tide t0"})
    )
    df = df.loc[df["Gas"].isin(["CH4", "CO2"])].copy()

    expected = pd.MultiIndex.from_product(
        [["CH4", "CO2"], ORDER], names=["Gas", "Predictor"]
    )
    df = df.set_index(["Gas", "Predictor"], verify_integrity=True)

    absent = expected.difference(df.index)
    extra = df.index.difference(expected)
    if len(absent) or len(extra):
        raise ValueError(
            f"Missing gas/predictor rows: {list(absent)}\n"
            f"Unexpected gas/predictor rows: {list(extra)}"
        )

    df = df.reindex(expected)
    df[NUMERIC] = df[NUMERIC].apply(pd.to_numeric, errors="raise")

    if not np.isfinite(df[NUMERIC].to_numpy(dtype=float)).all():
        raise ValueError("The plotting columns contain missing/infinite values.")
    if ((df[CI_LO] > df[CI_HI]) | (df[LOO_LO] > df[LOO_HI])).any():
        raise ValueError("At least one interval has reversed endpoints.")

    return df


# ============================================================
# 4. PANEL HEADERS AND LEGEND
# ============================================================

def add_panel_header(ax, letter, gas_name, gas_color):
    """Boxed letter attached to the outer top-left corner of the frame."""
    box_pad = 0.14
    pad_pt = box_pad * FONT["letter"]     # box padding in points

    badge = ax.annotate(
        f"{letter})",
        xy=(0, 1), xycoords="axes fraction",
        xytext=(pad_pt, pad_pt), textcoords="offset points",
        ha="left", va="bottom",
        fontsize=FONT["letter"], fontweight="bold", color="#111111",
        bbox=dict(
            boxstyle=f"square,pad={box_pad}",
            facecolor="white", edgecolor=C["border"], linewidth=0.9,
        ),
        annotation_clip=False, clip_on=False, zorder=10,
    )
    title = ax.annotate(
        gas_name,
        xy=(1, 0.5), xycoords=badge,
        xytext=(pad_pt + 6, 0), textcoords="offset points",
        ha="left", va="center",
        fontsize=FONT["title"], fontweight="bold", color=gas_color,
        annotation_clip=False, clip_on=False, zorder=10,
    )
    return badge, title


def marker_key(label, marker, fill, edge):
    return Line2D(
        [], [], label=label, linestyle="none", marker=marker,
        markersize=7.6, markerfacecolor=fill, markeredgecolor=edge,
        markeredgewidth=1.1,
    )


def line_key(label, color, width):
    return Line2D(
        [], [], label=label, color=color, linewidth=width,
        solid_capstyle="round",
    )


def add_legend(fig):
    # Legend fills down each column, so every column is one logical group:
    # all-plot estimates | interval types | sensitivity estimates.
    handles = [
        marker_key("All plots (95% CI excludes 0)", "o", C["ink"], C["ink"]),
        marker_key("All plots (95% CI includes 0)", "o", "white", C["ink"]),
        line_key("95% bootstrap CI", C["ci"], 3.8),
        line_key("Leave-one-out range", C["loo"], 2.6),
        marker_key("Excluding Plot 1", "s", C["excl"], C["excl"]),
        marker_key("NW only (n = 11)", "^", C["nw"], C["nw"]),
    ]
    legend = fig.legend(
        handles=handles, ncol=3, loc="upper center",
        bbox_to_anchor=(0.5, 1 - GAP["outside"] / (72 * FIG_HEIGHT)),
        fontsize=FONT["legend"],
        frameon=True, fancybox=True, framealpha=1,
        borderaxespad=0, borderpad=0.45,
        labelspacing=0.3, columnspacing=1.6,
        handlelength=1.65, handletextpad=0.48,
    )
    legend.get_frame().set(
        facecolor="#F6F9FB", edgecolor="#B9C6D0", linewidth=0.8,
    )
    for text in legend.get_texts():
        text.set_fontweight("bold")
    return legend


def stars(q):
    return "**" if q < 0.01 else "*" if q < 0.05 else ""


def tick_text(value, _):
    return f"{value:.2f}".replace("-", "−")


# ============================================================
# 5. DRAW ONE PANEL
# ============================================================

def draw_panel(ax, panel, letter, gas_key, gas_name, show_predictors):
    y = np.arange(len(ORDER), dtype=float)
    y_all = y - 0.17
    y_loo = y + 0.035
    y_nw = y + 0.24

    # Alternate full-width row bands, tinted per gas (as in Figure 4).
    for i in range(0, len(y), 2):
        ax.axhspan(i - 0.5, i + 0.5, color=GAS_BAND[gas_key], lw=0, zorder=0)

    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(len(y) - 1 + 0.55, -0.55)
    ax.set_yticks(y, labels=DISPLAY)
    ax.set_xticks(np.linspace(-1, 1, 9))
    ax.xaxis.set_major_formatter(FuncFormatter(tick_text))

    # No vertical grid lines; only the dashed zero reference line.
    ax.axvline(0, color=C["zero"], ls=(0, (4, 3)), lw=0.95, zorder=2)

    ax.hlines(
        y_all, panel[CI_LO], panel[CI_HI],
        color=C["ci"], lw=3.8, zorder=3, capstyle="round",
    )
    ax.hlines(
        y_loo, panel[LOO_LO], panel[LOO_HI],
        color=C["loo"], lw=2.6, zorder=3, capstyle="round",
    )

    rho = panel[RHO].to_numpy(dtype=float)
    excludes_zero = ((panel[CI_LO] > 0) | (panel[CI_HI] < 0)).to_numpy()

    for mask, face in [(excludes_zero, C["ink"]), (~excludes_zero, "white")]:
        ax.scatter(
            rho[mask], y_all[mask],
            marker="o", s=52, facecolor=face, edgecolor=C["ink"],
            linewidth=1.15, zorder=6,
        )

    ax.scatter(
        panel[EXCL], y_loo, marker="s", s=39,
        facecolor=C["excl"], edgecolor="white", linewidth=0.5, zorder=5,
    )
    ax.scatter(
        panel[NW], y_nw, marker="^", s=58,
        facecolor=C["nw"], edgecolor="white", linewidth=0.5, zorder=5,
    )

    # Fill is based on the full-precision CI; stars use BH-adjusted q.
    for i in np.flatnonzero(excludes_zero):
        number = f"{rho[i]:+.2f}".replace("-", "−")
        starred = stars(panel[Q].iloc[i]) != ""
        ax.annotate(
            f"ρ = {number}{stars(panel[Q].iloc[i])}",
            xy=(rho[i], y_all[i]), xytext=(0, 4.8),
            textcoords="offset points", ha="center", va="bottom",
            fontsize=FONT["rho"], color=C["ink"],
            fontweight="bold" if starred else "normal", zorder=7,
        )

    ax.tick_params(
        axis="x", direction="in", length=3.2, width=0.8,
        pad=4, labelsize=FONT["xtick"], top=False,
    )
    ax.tick_params(
        axis="y", direction="in", length=3.2 if show_predictors else 0,
        width=0.8, pad=6, labelsize=FONT["predictor"],
        labelleft=show_predictors, right=False,
    )
    for label in ax.get_yticklabels():
        label.set_fontweight("bold")

    # Full outer border on BOTH panels, including top and right sides.
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(C["border"])
        spine.set_linewidth(0.95)
        spine.set_zorder(9)

    return add_panel_header(ax, letter, gas_name, GAS_COLOR[gas_key])


# ============================================================
# 6. COMPACT LAYOUT USING MEASURED TEXT SIZES
# ============================================================

def arrange_figure(fig, axes, headers, legend, xlabel, note):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.bbox.width, fig.bbox.height
    pt = fig.dpi / 72
    outer = GAP["outside"] * pt

    # Left margin: only as wide as the longest predictor label requires.
    first_ax = axes[0]
    label_left = min(
        text.get_window_extent(renderer).x0
        for text in first_ax.get_yticklabels() if text.get_visible()
    )
    left = outer + first_ax.bbox.x0 - label_left

    # Leave just enough room for the outermost x-tick label.
    last_ax = axes[-1]
    last_tick_right = max(
        text.get_window_extent(renderer).x1
        for text in last_ax.get_xticklabels() if text.get_visible()
    )
    right = width - outer - max(0, last_tick_right - last_ax.bbox.x1)

    # Measure the boxed headers, not just the plain letter text.
    header_height = max(
        max(
            badge.get_bbox_patch().get_window_extent(renderer).y1,
            title.get_window_extent(renderer).y1,
        ) - ax.bbox.y1
        for ax, (badge, title) in zip(axes, headers)
    )
    top = (
        legend.get_window_extent(renderer).y0
        - GAP["legend_to_header"] * pt
        - header_height
    )

    note_height = note.get_window_extent(renderer).height
    xlabel_height = xlabel.get_window_extent(renderer).height
    note_bottom = outer
    xlabel_bottom = note_bottom + note_height + GAP["xlabel_to_note"] * pt

    ticks_bottom = min(
        text.get_window_extent(renderer).y0
        for text in first_ax.get_xticklabels() if text.get_visible()
    )
    tick_depth = first_ax.bbox.y0 - ticks_bottom
    bottom = xlabel_bottom + xlabel_height + GAP["ticks_to_xlabel"] * pt + tick_depth

    gap = GAP["between_panels"] * pt
    panel_width = (right - left - gap) / 2

    for i, ax in enumerate(axes):
        ax.set_position([
            (left + i * (panel_width + gap)) / width,
            bottom / height,
            panel_width / width,
            (top - bottom) / height,
        ])

    xlabel.set_position(((left + right) / (2 * width), xlabel_bottom / height))
    note.set_position((0.5, note_bottom / height))

    # Checks: boxed letters sit exactly on the frame corner, nothing is clipped.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, (badge, title) in zip(axes, headers):
        patch = badge.get_bbox_patch().get_window_extent(renderer)
        assert abs(patch.x0 - ax.bbox.x0) < 1.5 and abs(patch.y0 - ax.bbox.y1) < 1.5, (
            "Panel letter is not attached to the frame corner."
        )
    for artist in (legend, xlabel, note):
        box = artist.get_window_extent(renderer)
        assert box.x0 >= 0 and box.x1 <= width and box.y0 >= 0 and box.y1 <= height, (
            "A figure element is clipped by the canvas."
        )


# ============================================================
# 7. CREATE, SAVE AND DISPLAY
# ============================================================

data = read_associations()

with mpl.rc_context(style):
    fig, axes = plt.subplots(
        1, 2, figsize=(FIG_WIDTH, FIG_HEIGHT), dpi=120, sharey=True,
        layout="none",
    )

    try:
        legend = add_legend(fig)
        headers = [
            draw_panel(axes[0], data.loc["CH4"], "a", "CH4", "CH₄", True),
            draw_panel(axes[1], data.loc["CO2"], "b", "CO2", "CO₂", False),
        ]

        xlabel = fig.text(
            0.5, 0.06, "Spearman ρ",
            ha="center", va="bottom",
            fontsize=FONT["xlabel"], fontweight="bold",
        )
        note = fig.text(
            0.5, 0.01,
            "Stars denote BH-adjusted q across 14 associations: "
            "* q < 0.05; ** q < 0.01.",
            ha="center", va="bottom", fontsize=FONT["note"], color=C["note"],
        )

        arrange_figure(fig, axes, headers, legend, xlabel, note)

        png = OUT_DIR / f"{STEM}.png"
        tif = OUT_DIR / f"{STEM}.tif"

        fig.savefig(png, dpi=DPI, facecolor="white")
        fig.savefig(
            tif, format="tiff", dpi=DPI, facecolor="white",
            pil_kwargs={"compression": "tiff_lzw"},
        )

        plt.show()

    finally:
        plt.close(fig)

print(f"Font used: {family}")
print(f"PNG: {png}")
print(f"TIF: {tif}")
