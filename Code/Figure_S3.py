

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath
from scipy.stats import spearmanr, t as student_t


# ============================================================
# 1. WORKBOOK AND OUTPUT
# ============================================================
BASE_DIR = Path(__file__).resolve().parents[1]
WORKBOOK = BASE_DIR / "Data" / "Figure_S3_Data.xlsx"

if not WORKBOOK.is_file():
    raise FileNotFoundError(f"Figure S3 workbook not found:\n{WORKBOOK}")

OUT_DIR = BASE_DIR / "figure_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PNG_PATH = OUT_DIR / "Figure_S3_tide_elevation_lag.png"
TIF_PATH = OUT_DIR / "Figure_S3_tide_elevation_lag.tif"
EXPORT_DPI = 600


# ============================================================
# 2. APPEARANCE — font sizes, colours and spacing are set here
# ============================================================
FIGSIZE = (12.8, 4.85)

FONT = {
    "panel_letter": 14,
    "panel_title": 15,
    "axis_label": 13.5,
    "tick": 11.5,
    "legend": 12.8,
    "annotation": 12.6,     # text inside the panels
}

available_fonts = {f.name for f in font_manager.fontManager.ttflist}
FONT_FAMILY = next(
    name for name in ("Times New Roman", "Liberation Serif", "DejaVu Serif")
    if name in available_fonts
)

INK = "#202A33"
TEXT_INSIDE = "#000000"     # all text drawn inside the panels
BORDER = "#292929"
REF = "#606B76"             # reference lines (not text)
BAND = "#E3EAF1"
PEAK_BAND = "#EDF1F5"

STYLE = {
    "font.family": FONT_FAMILY,
    "font.size": 12,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.labelsize": FONT["axis_label"],
    "axes.labelweight": "bold",
    "axes.labelpad": 5,
    "axes.edgecolor": BORDER,
    "axes.linewidth": 0.95,
    "axes.unicode_minus": True,
    "axes.grid": False,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": FONT["tick"],
    "ytick.labelsize": FONT["tick"],
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.width": 0.85,
    "ytick.major.width": 0.85,
    "legend.fontsize": FONT["legend"],
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}

# Cluster: (colour, marker, base scatter area in points squared)
# Marker shapes and relative sizes follow Figures 3-5.
CLUSTERS = {
    "NW": ("#1175AF", "s", 56 * 0.95),
    "NE": ("#D55E00", "v", 56 * 1.20),
    "W":  ("#17A431", "o", 56 * 1.10),
    "E":  ("#E51889", "D", 56 * 0.88),
}

# Gas: (display label, colour, marker) — same gas colours as Figures 4 and S2
GASES = {
    "CH4": ("CH₄", "#0072B2", "o"),
    "CO2": ("CO₂", "#7B3FA0", "s"),
}

# Ring around the NW cluster in panel a (set RING_CLUSTER = None to remove)
RING_CLUSTER = "NW"
RING_LABEL = "NW cluster"   # italic label, placed where there is free space
RING_MARGIN = 1.10          # >1 enlarges the ring around the outermost point
RING_FILL_ALPHA = 0.07
RING_LINEWIDTH = 1.4

LAGS = np.array([-4, -3, -2, -1, 0])
TIDE_COLS = ["Tide t-4", "Tide t-3", "Tide t-2", "Tide t-1", "Tide t0"]
OFFSET_M = 0.146


# ============================================================
# 3. READ C1 DATA AND CALCULATE CORRELATIONS
# ============================================================
def read_c1(sheet, required):
    df = pd.read_excel(WORKBOOK, sheet_name=sheet, header=3).dropna(how="all")
    df.columns = df.columns.astype(str).str.strip()

    missing = sorted(set(["Campaign", *required]) - set(df.columns))
    if missing:
        raise ValueError(f"Sheet '{sheet}' is missing columns: {missing}")

    mask = df["Campaign"].astype(str).str.strip().eq("C1")
    df = df.loc[mask, required].copy()
    if df.empty:
        raise ValueError(f"No C1 records found in '{sheet}'.")
    return df


# Panel a: the Data sheet holds several records per plot, so reduce to one
# point per plot (after checking that each plot has a single elevation/tide).
data = read_c1("Data", ["PlotID", "PlotElevation_m", "Tide_t0", "Cluster"])
for col in ["PlotElevation_m", "Tide_t0"]:
    data[col] = pd.to_numeric(data[col], errors="coerce")

data = data.dropna(subset=["PlotElevation_m", "Tide_t0", "Cluster"]).copy()
data["Cluster"] = data["Cluster"].astype(str).str.strip().str.upper()
data["PlotID"] = data["PlotID"].astype(str).str.strip()

if data.empty:
    raise ValueError("Panel A: no complete elevation/tide observations.")
unknown = sorted(set(data["Cluster"]) - set(CLUSTERS))
if unknown:
    raise ValueError(f"Panel A: unrecognised cluster labels: {unknown}")

spread = data.groupby("PlotID")[["PlotElevation_m", "Tide_t0"]].nunique()
if (spread > 1).any().any():
    raise ValueError("Panel A: a plot has more than one elevation or tide value.")
data = data.drop_duplicates("PlotID").reset_index(drop=True)
N_PLOTS = len(data)

visits = read_c1("Plot_Visits", ["CH4 median", "CO2 median", *TIDE_COLS])
visits = visits.apply(pd.to_numeric, errors="coerce")

lag_rhos = {}
sample_sizes = []

for gas in GASES:
    vals = []
    for tide_col in TIDE_COLS:
        pair = visits[[f"{gas} median", tide_col]].dropna()
        n = len(pair)
        if n < 3 or pair.nunique().min() < 2:
            raise ValueError(
                f"Cannot calculate Spearman ρ for {gas} vs {tide_col}: "
                "too few complete observations or a constant column."
            )
        vals.append(float(spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])[0]))
        sample_sizes.append(n)
    lag_rhos[gas] = np.asarray(vals)

# A common reference line is meaningful only if all comparisons have the
# same number of complete pairs (t-based approximation to p = 0.05).
rho_crit = None
if len(set(sample_sizes)) == 1:
    dfree = sample_sizes[0] - 2
    tcrit = student_t.ppf(0.975, df=dfree)
    rho_crit = float(tcrit / np.sqrt(tcrit**2 + dfree))
else:
    print("Panel B: pair counts differ; common p = 0.05 line omitted.")


# ============================================================
# 4. REUSABLE PANEL STYLING
# ============================================================
def style_panel(ax):
    """Full rectangular frame; no grid lines."""
    ax.set_axisbelow(True)
    ax.grid(False)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(BORDER)
        spine.set_linewidth(0.95)
        spine.set_zorder(8)

    ax.tick_params(top=False, right=False, pad=4)


BOX_PAD = 0.13
BADGES = []


def panel_header(ax, letter, title):
    """Boxed panel letter attached to the frame's outer top-left corner."""
    pad_pt = BOX_PAD * FONT["panel_letter"]

    badge = ax.annotate(
        f"{letter})",
        xy=(0, 1), xycoords="axes fraction",
        xytext=(pad_pt, pad_pt), textcoords="offset points",
        ha="left", va="bottom",
        fontsize=FONT["panel_letter"], fontweight="bold", color="#111111",
        bbox=dict(
            boxstyle=f"square,pad={BOX_PAD}",
            facecolor="white", edgecolor=BORDER, linewidth=0.95,
        ),
        annotation_clip=False, clip_on=False, zorder=10,
    )
    ax.annotate(
        title,
        xy=(1, 0.5), xycoords=badge,
        xytext=(pad_pt + 6, 0), textcoords="offset points",
        ha="left", va="center",
        fontsize=FONT["panel_title"], fontweight="bold", color="#111111",
        annotation_clip=False, clip_on=False, zorder=10,
    )
    BADGES.append((ax, badge))


LEGEND_STYLE = dict(
    frameon=False,
    borderaxespad=0.6,
    borderpad=0.1,
    handletextpad=0.45,
    labelspacing=0.24,
)


def cluster_ring(ax, x, y, color, margin, fill_alpha, linewidth):
    """Dashed minimum-area ellipse that encloses every point of a cluster."""
    pts = np.column_stack([x, y]).astype(float)
    if len(pts) < 3:
        raise ValueError("Need at least three points for a cluster ring.")

    # Work in axis-fraction units so the ring looks like a clean ellipse on
    # the page even though the x and y axes have different scales.
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    span = np.array([xlim[1] - xlim[0], ylim[1] - ylim[0]])
    origin = np.array([xlim[0], ylim[0]])
    unit = (pts - origin) / span

    # Khachiyan's algorithm for the minimum-volume enclosing ellipse
    n, d = unit.shape
    q = np.vstack([unit.T, np.ones(n)])
    u = np.full(n, 1.0 / n)
    for _ in range(500):
        v = q @ np.diag(u) @ q.T
        m = np.einsum("ij,ji->i", q.T @ np.linalg.inv(v), q)
        j = int(np.argmax(m))
        step = (m[j] - d - 1) / ((d + 1) * (m[j] - 1))
        new_u = (1 - step) * u
        new_u[j] += step
        if np.linalg.norm(new_u - u) < 1e-9:
            u = new_u
            break
        u = new_u
    centre = unit.T @ u
    shape = np.linalg.inv(unit.T @ np.diag(u) @ unit - np.outer(centre, centre)) / d
    vals, vecs = np.linalg.eigh(shape)
    radii = 1.0 / np.sqrt(vals) * margin

    t = np.linspace(0, 2 * np.pi, 361)
    outline = centre + (vecs @ np.vstack([radii[0] * np.cos(t),
                                          radii[1] * np.sin(t)])).T
    outline = outline * span + origin

    ax.fill(outline[:, 0], outline[:, 1], facecolor=color, alpha=fill_alpha,
            edgecolor="none", zorder=1.5)
    ax.plot(outline[:, 0], outline[:, 1], color=color, linewidth=linewidth,
            linestyle=(0, (5, 3)), zorder=3, solid_capstyle="round")
    return outline


def place_ring_label(ax, outline, text, avoid, all_points):
    """Put an italic label next to the ring in the first free position.

    Tries above, below, right, then left of the ring and keeps the first
    position that stays inside the panel and touches no point, no other
    text and not the ring itself.
    """
    fig = ax.figure
    cx = 0.5 * (outline[:, 0].min() + outline[:, 0].max())
    cy = 0.5 * (outline[:, 1].min() + outline[:, 1].max())
    options = [
        ("above", (cx, outline[:, 1].max()), (0, 6), "center", "bottom"),
        ("below", (cx, outline[:, 1].min()), (0, -6), "center", "top"),
        ("right", (outline[:, 0].max(), cy), (7, 0), "left", "center"),
        ("left", (outline[:, 0].min(), cy), (-7, 0), "right", "center"),
    ]
    pad = 6 * fig.dpi / 72
    ring_px = ax.transData.transform(outline)
    point_px = ax.transData.transform(all_points)

    for name, xy, offset, ha, va in options:
        label = ax.annotate(
            text, xy=xy, xytext=offset, textcoords="offset points",
            ha=ha, va=va, fontsize=FONT["annotation"], fontstyle="italic",
            color=CLUSTERS[RING_CLUSTER][0], zorder=6,
        )
        fig.canvas.draw()
        box = label.get_window_extent(fig.canvas.get_renderer())
        inside_panel = (box.x0 > ax.bbox.x0 and box.x1 < ax.bbox.x1
                        and box.y0 > ax.bbox.y0 and box.y1 < ax.bbox.y1)

        def hits(px, margin):
            return bool(((px[:, 0] > box.x0 - margin) & (px[:, 0] < box.x1 + margin)
                         & (px[:, 1] > box.y0 - margin) & (px[:, 1] < box.y1 + margin)
                         ).any())

        clear = (
            inside_panel
            and not hits(point_px, pad)
            and not hits(ring_px, 1.5)
            and not any(box.overlaps(a.get_window_extent(fig.canvas.get_renderer()))
                        for a in avoid)
        )
        if clear:
            return label, name
        label.remove()
    raise RuntimeError("No free position found for the cluster label.")


# ============================================================
# 5. BUILD FIGURE S3
# ============================================================
with plt.rc_context(STYLE):
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=FIGSIZE, dpi=150, constrained_layout=True
    )
    fig.set_constrained_layout_pads(
        w_pad=0.045, h_pad=0.045, wspace=0.025, hspace=0.0
    )

    for ax in (ax_a, ax_b):
        style_panel(ax)

    # --------------------------------------------------------
    # PANEL A — recorded tide vs surveyed elevation
    # --------------------------------------------------------
    panel_header(ax_a, "a", "Recorded tide and plot elevation")

    ax_a.set_xlim(1.38, 2.95)
    ax_a.set_ylim(0.20, 3.18)
    ax_a.set_xticks(np.arange(1.4, 2.81, 0.2))
    ax_a.set_yticks(np.arange(0.5, 3.01, 0.5))
    ax_a.set_xlabel("Surveyed plot elevation (m, HKPD)")
    ax_a.set_ylabel("Gauge tide height (m; Chart Datum)")

    x_line = np.linspace(
        data[["PlotElevation_m", "Tide_t0"]].min().min(),
        data[["PlotElevation_m", "Tide_t0"]].max().max(),
        200,
    )
    ax_a.fill_between(
        x_line, x_line - OFFSET_M, x_line + OFFSET_M,
        color=BAND, linewidth=0, zorder=1,
    )
    ax_a.plot(
        x_line, x_line, color=REF,
        linewidth=1.25, linestyle=(0, (4, 3)), zorder=2,
    )

    # The label follows the displayed diagonal even if the size changes.
    x_label = 2.18
    diag_text = ax_a.text(
        x_label, x_label + OFFSET_M + 0.025,
        "1:1 line ± 0.146 m datum offset",
        rotation=45, transform_rotates_text=True, rotation_mode="anchor",
        ha="center", va="bottom",
        fontsize=FONT["annotation"], color=TEXT_INSIDE, zorder=4,
    )

    # Ring around one cluster (drawn first so the points sit on top of it)
    ring_outline = None
    if RING_CLUSTER is not None:
        ring_pts = data.loc[data["Cluster"].eq(RING_CLUSTER)]
        if len(ring_pts) >= 3:
            ring_outline = cluster_ring(
                ax_a, ring_pts["PlotElevation_m"], ring_pts["Tide_t0"],
                CLUSTERS[RING_CLUSTER][0], RING_MARGIN,
                RING_FILL_ALPHA, RING_LINEWIDTH,
            )

    cluster_handles = []
    for cluster, (color, marker, size) in CLUSTERS.items():
        sub = data.loc[data["Cluster"].eq(cluster)]
        if sub.empty:
            continue

        ax_a.scatter(
            sub["PlotElevation_m"], sub["Tide_t0"],
            marker=marker, s=size,
            facecolor=color, edgecolor="white",
            linewidth=0.8, zorder=5,
        )
        cluster_handles.append(
            Line2D(
                [], [], linestyle="none", marker=marker,
                markersize=np.sqrt(size),
                markerfacecolor=color, markeredgecolor="white",
                markeredgewidth=0.8, label=cluster,
            )
        )

    legend_a = ax_a.legend(
        handles=cluster_handles, loc="upper left", ncol=len(cluster_handles),
        handlelength=0.9, columnspacing=1.1, labelcolor=TEXT_INSIDE,
        **LEGEND_STYLE,
    )

    # Plot 1 is the only plot inside the datum-offset band (and the plot
    # excluded in the sensitivity analysis), so it is named directly.
    plot_one = data.loc[data["PlotID"].str.fullmatch(r"(?i)plot\s*1")]
    plot_one_text = None
    if len(plot_one) == 1:
        plot_one_text = ax_a.annotate(
            "Plot 1",
            xy=(plot_one["PlotElevation_m"].iloc[0], plot_one["Tide_t0"].iloc[0]),
            xytext=(8, -7), textcoords="offset points",
            ha="left", va="top", fontsize=FONT["annotation"],
            color=TEXT_INSIDE, zorder=6,
        )

    n_text = ax_a.text(
        0.985, 0.025, f"n = {N_PLOTS} plots (C1)",
        transform=ax_a.transAxes, ha="right", va="bottom",
        fontsize=FONT["annotation"], color=TEXT_INSIDE, fontstyle="italic",
    )

    # Italic cluster label in the best free spot next to the ring
    ring_label, ring_label_side = None, None
    if ring_outline is not None and RING_LABEL:
        avoid = [legend_a, n_text, diag_text]
        if plot_one_text is not None:
            avoid.append(plot_one_text)
        ring_label, ring_label_side = place_ring_label(
            ax_a, ring_outline, RING_LABEL, avoid,
            data[["PlotElevation_m", "Tide_t0"]].to_numpy(),
        )

    # --------------------------------------------------------
    # PANEL B — plot-level Spearman correlations across lags
    # --------------------------------------------------------
    panel_header(ax_b, "b", "Tide height association")

    ax_b.set_xlim(-4.25, 0.25)
    all_rhos = np.concatenate(list(lag_rhos.values()))
    y_bottom = min(-0.32, float(all_rhos.min()) - 0.08)
    y_top = max(0.74, float(all_rhos.max()) + 0.26)
    if rho_crit is not None:
        y_top = max(y_top, rho_crit + 0.30)
    ax_b.set_ylim(y_bottom, y_top)

    ax_b.set_xticks(LAGS, labels=["−4", "−3", "−2", "−1", "0"])
    ax_b.set_xlabel("Hours relative to chamber deployment")
    ax_b.set_ylabel("Plot-level Spearman ρ")

    ax_b.axvspan(-2.16, -1.84, color=PEAK_BAND, linewidth=0, zorder=0)
    ax_b.axhline(0, color="#808991", linestyle=(0, (4, 3)), linewidth=1.0, zorder=2)

    if rho_crit is not None:
        for level in (-rho_crit, rho_crit):
            if y_bottom < level < y_top:
                ax_b.axhline(
                    level, color=REF, linestyle=":", linewidth=1.2, zorder=2,
                )
        crit_text = ax_b.annotate(
            "p ≈ 0.05",
            xy=(0.97, rho_crit),
            xycoords=ax_b.get_yaxis_transform(),  # axes x, data y
            xytext=(0, 4), textcoords="offset points",
            ha="right", va="bottom",
            fontsize=FONT["annotation"], fontstyle="italic", color=TEXT_INSIDE,
        )

    for gas, (label, color, marker) in GASES.items():
        ax_b.plot(
            LAGS, lag_rhos[gas],
            label=label, color=color, linewidth=2.0,
            marker=marker, markersize=7.6,
            markerfacecolor=color, markeredgecolor="white",
            markeredgewidth=0.85, solid_capstyle="round", zorder=5,
        )

    # Call −2 h a peak only if it contains the highest observed rho.
    idx = int(np.flatnonzero(LAGS == -2)[0])
    peak_gas = max(GASES, key=lambda g: lag_rhos[g][idx])
    at_minus_two = float(lag_rhos[peak_gas][idx])
    is_peak = np.isclose(at_minus_two, all_rhos.max())
    lag_label = "Peak lag (−2 h)" if is_peak else "Lag: −2 h"

    pair = visits[[f"{peak_gas} median", "Tide t-2"]].dropna()
    peak_p = float(spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])[1])
    sign = "+" if at_minus_two >= 0 else "−"
    stat_label = (
        f"{GASES[peak_gas][0]} ρ = {sign}{abs(at_minus_two):.2f}, "
        f"nominal p = {peak_p:.3f}"
    )

    label_y = at_minus_two
    if rho_crit is not None and 0 <= rho_crit - label_y < 0.08:
        label_y = rho_crit

    small = FONT["annotation"] - 0.6
    stat_text = ax_b.annotate(
        stat_label, xy=(-2, label_y),
        xytext=(0, 5), textcoords="offset points",
        ha="center", va="bottom", fontsize=small, color=TEXT_INSIDE, zorder=6,
    )
    peak_text = ax_b.annotate(
        lag_label, xy=(-2, label_y),
        xytext=(0, 5 + 1.35 * small + 2), textcoords="offset points",
        ha="center", va="bottom", fontsize=FONT["annotation"],
        fontweight="bold", color=TEXT_INSIDE, zorder=6,
    )

    legend_b = ax_b.legend(
        loc="upper right", handlelength=1.7, labelcolor=TEXT_INSIDE,
        **LEGEND_STYLE,
    )

    # --------------------------------------------------------
    # CHECKS AND EXPORT
    # --------------------------------------------------------
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, badge in BADGES:
        patch = badge.get_bbox_patch().get_window_extent(renderer)
        assert abs(patch.x0 - ax.bbox.x0) < 1.5 and abs(patch.y0 - ax.bbox.y1) < 1.5, (
            "Panel letter is not attached to the frame corner."
        )

    legend_box = legend_b.get_window_extent(renderer)
    for text in (peak_text, stat_text):
        box = text.get_window_extent(renderer)
        assert not box.overlaps(legend_box), "Peak label overlaps the legend."
        assert (box.x0 > ax_b.bbox.x0 and box.x1 < ax_b.bbox.x1
                and box.y1 < ax_b.bbox.y1), "Peak label leaves the panel."

    if rho_crit is not None:
        crit_box = crit_text.get_window_extent(renderer)
        assert not crit_box.overlaps(peak_text.get_window_extent(renderer)), (
            "'p ≈ 0.05' overlaps the peak label."
        )
        assert not crit_box.overlaps(legend_box), "'p ≈ 0.05' overlaps the legend."

    if ring_outline is not None:
        lo = ax_a.transData.transform(ring_outline).min(axis=0)
        hi = ax_a.transData.transform(ring_outline).max(axis=0)
        assert (lo > [ax_a.bbox.x0, ax_a.bbox.y0]).all() and (
            hi < [ax_a.bbox.x1, ax_a.bbox.y1]).all(), "Cluster ring leaves the panel."
        others = data.loc[~data["Cluster"].eq(RING_CLUSTER)]
        stray = MplPath(ring_outline).contains_points(
            others[["PlotElevation_m", "Tide_t0"]].to_numpy()
        )
        assert not stray.any(), "Cluster ring also encloses plots from other clusters."

    leg_a_box = legend_a.get_window_extent(renderer)
    assert not leg_a_box.overlaps(n_text.get_window_extent(renderer))

    save_options = dict(
        dpi=EXPORT_DPI,
        bbox_inches="tight",
        pad_inches=0.055,
        facecolor="white",
    )

    try:
        fig.savefig(PNG_PATH, format="png", **save_options)
        fig.savefig(
            TIF_PATH, format="tiff",
            pil_kwargs={"compression": "tiff_lzw"},
            **save_options,
        )
        plt.show()
    finally:
        plt.close(fig)

print(f"Font used: {FONT_FAMILY}")
print(f"Plots in panel a: {N_PLOTS}")
if ring_label is not None:
    print(f"Cluster label placed: {ring_label_side} of the ring")
print(f"Saved PNG: {PNG_PATH}")
print(f"Saved TIF: {TIF_PATH}")
