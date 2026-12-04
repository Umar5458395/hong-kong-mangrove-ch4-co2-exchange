from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from matplotlib import font_manager
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator, NullFormatter
from matplotlib.transforms import Bbox
from scipy.stats import spearmanr, t as student_t


# ============================================================
# 1. FILES AND USER SETTINGS
# ============================================================
BASE_DIR = Path(__file__).resolve().parents[1]
WORKBOOK = BASE_DIR / "Data" / "Figure_S4_Data.xlsx"

if not WORKBOOK.is_file():
    raise FileNotFoundError(f"Figure S4 workbook not found:\n{WORKBOOK}")

OUT_DIR = BASE_DIR / "figure_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

STEM = "Figure_S4_NW_seasonal_confounding"
PDF_PATH = OUT_DIR / f"{STEM}.pdf"
PNG_PATH = OUT_DIR / f"{STEM}.png"
TIF_PATH = OUT_DIR / f"{STEM}.tif"

COLOR_BY_DATE = True
N_DATE_BANDS = 12
SHOW_TRENDS = True
EXPORT_DPI = 600

# Extra width is for the vertical legend, not for a fourth panel.
FIGSIZE = (13.8, 10.2) if COLOR_BY_DATE else (13.8, 9.55)


# ============================================================
# 2. FIGURE STYLE — ORIGINAL COLOURS, BLACK TEXT, NO GRID
# ============================================================
FONT = {
    "letter": 14,
    "title": 15,
    "axis": 13.5,
    "tick": 11.5,
    "stat": 11.5,
}

available_fonts = {f.name for f in font_manager.fontManager.ttflist}
FONT_FAMILY = next(
    (
        f for f in ("Times New Roman", "Liberation Serif", "DejaVu Serif")
        if f in available_fonts
    ),
    "serif",
)

BLACK = "#000000"
FRAME = "#262626"
NW_BLUE = "#0072B2"
TREND = "#12324A"
BAND = "#5FA3D0"

BADGE_GREY_FILL = "#F4F6F8"
BADGE_GREY_EDGE = "#C9D1D8"
BADGE_RED_FILL = "#FDECEA"
BADGE_RED_EDGE = "#B3261E"

MARKER_SIZE = 50
MARKER_EDGE = 0.55
FRAME_LW = 0.95

# Original palette. The discrete swatches are sampled from this palette.
ORIGINAL_SEASON = LinearSegmentedColormap.from_list(
    "original_season",
    ["#17417A", "#0072B2", "#4FB3BF", "#F2C14E", "#D55E00"],
)

STYLE = {
    "font.family": FONT_FAMILY,
    "mathtext.fontset": "stix",
    "font.size": FONT["tick"],
    "text.color": BLACK,
    "axes.labelcolor": BLACK,
    "axes.titlecolor": BLACK,
    "axes.labelsize": FONT["axis"],
    "axes.labelweight": "bold",
    "axes.labelpad": 4,
    "axes.edgecolor": FRAME,
    "axes.linewidth": FRAME_LW,
    "axes.unicode_minus": True,
    "axes.grid": False,
    "xtick.color": BLACK,
    "ytick.color": BLACK,
    "xtick.labelsize": FONT["tick"],
    "ytick.labelsize": FONT["tick"],
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.width": 0.85,
    "ytick.major.width": 0.85,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


# ============================================================
# 3. LOAD C1 / NW DATA
# ============================================================
CH4 = "CH4 median"
CO2 = "CO2 median"
TEMP = "Soil temp"
DATE = "Date"
DN = "Date_num"

numeric_cols = ["Salinity", "Organic P", TEMP, CH4, CO2]
required = ["Campaign", "Cluster", DATE, *numeric_cols]

df = pd.read_excel(
    WORKBOOK, sheet_name="Plot_Visits", header=3, engine="openpyxl"
)
df.columns = df.columns.astype(str).str.strip()

missing = sorted(set(required) - set(df.columns))
if missing:
    raise ValueError(f"Plot_Visits sheet mein columns missing hain: {missing}")

keep = (
    df["Campaign"].astype(str).str.strip().str.upper().eq("C1")
    & df["Cluster"].astype(str).str.strip().str.upper().eq("NW")
)
nw = df.loc[keep, required].copy()

if nw.empty:
    raise ValueError("Plot_Visits mein C1 / NW records nahi mile.")

nw[DATE] = pd.to_datetime(nw[DATE], errors="coerce")

for col in numeric_cols:
    nw[col] = pd.to_numeric(nw[col], errors="coerce")
nw[numeric_cols] = nw[numeric_cols].replace([np.inf, -np.inf], np.nan)

if nw[DATE].nunique() < 2:
    raise ValueError("Date panels ke liye kam az kam do distinct dates chahiye.")
if COLOR_BY_DATE and nw[DATE].isna().any():
    raise ValueError("Date colours ke liye har NW record ki valid date chahiye.")
if nw[CH4].dropna().le(0).any():
    raise ValueError("CH₄ log scale ke liye positive values chahiye.")

nw[DN] = mdates.date2num(nw[DATE].to_numpy())

first_date = nw[DATE].min()
last_date = nw[DATE].max()
year_text = (
    str(first_date.year) if first_date.year == last_date.year
    else f"{first_date.year}–{last_date.year}"
)

date_min = float(nw[DN].min())
date_max = float(nw[DN].max())
date_pad = max(2.5, 0.055 * (date_max - date_min))
date_limits = (date_min - date_pad, date_max + date_pad)

date_ticks = pd.date_range(first_date, last_date, periods=4).normalize()
date_tick_nums = mdates.date2num(date_ticks.to_numpy())


# ============================================================
# 4. DISCRETE DATE COLOURS — SHARED BY POINTS AND LEGEND
# ============================================================
if not 2 <= N_DATE_BANDS <= 256:
    raise ValueError("N_DATE_BANDS must be between 2 and 256.")

date_edges = np.linspace(date_min, date_max, N_DATE_BANDS + 1)
date_cmap = ListedColormap(
    ORIGINAL_SEASON(np.linspace(0, 1, N_DATE_BANDS)),
    name="discrete_original_season",
)
date_norm = BoundaryNorm(date_edges, ncolors=date_cmap.N, clip=True)

X_LABEL = {
    "Salinity": "Salinity (ppt)",
    "Organic P": "Organic P (mg kg⁻¹)",
    TEMP: "Soil temperature (°C)",
    DATE: f"First-visit date ({year_text})",
}
Y_LABEL = {
    CH4: "CH₄ (µmol m⁻² h⁻¹)",
    CO2: "CO₂ (mmol m⁻² h⁻¹)",
    TEMP: "Soil temperature (°C)",
}

PANELS = [
    # Row 1: CH₄ vs. environmental variables
    ("a", "Salinity",  CH4,  "CH₄ vs. salinity"),
    ("b", "Organic P", CH4,  "CH₄ vs. organic P"),
    ("c", TEMP,        CH4,  "CH₄ vs. soil temperature"),

    # Row 2: CO₂ vs. the same variables, in the same column order
    ("d", "Salinity",  CO2,  "CO₂ vs. salinity"),
    ("e", "Organic P", CO2,  "CO₂ vs. organic P"),
    ("f", TEMP,        CO2,  "CO₂ vs. soil temperature"),

    # Row 3: all three date panels
    ("g", DATE,        CH4,  "CH₄ vs. date"),
    ("h", DATE,        CO2,  "CO₂ vs. date"),
    ("i", DATE,        TEMP, "Soil temperature vs. date"),
]


# ============================================================
# 5. CORRELATIONS AND DESCRIPTIVE TREND BANDS
# ============================================================
def format_stat(rho, p):
    rho_text = f"{rho:+.2f}".replace("-", "−")
    p_text = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
    return f"ρ = {rho_text}, {p_text}"


def ols_band(x, y, log_y=False):
    """Linear fit and pointwise 95% confidence interval for the mean."""
    z = np.log10(y) if log_y else y
    n = len(x)
    xc = x - x.mean()
    sxx = np.dot(xc, xc)
    slope = np.dot(xc, z - z.mean()) / sxx

    grid = np.linspace(x.min(), x.max(), 200)
    gc = grid - x.mean()
    fit = z.mean() + slope * gc
    residual = z - (z.mean() + slope * xc)
    se = np.sqrt(np.dot(residual, residual) / (n - 2))
    half = (
        student_t.ppf(0.975, df=n - 2)
        * se * np.sqrt(1 / n + gc**2 / sxx)
    )

    curves = np.array([fit, fit - half, fit + half])
    if log_y:
        curves = 10.0**curves
    return grid, curves[0], curves[1], curves[2]


data = {}
extents = {CH4: [], CO2: [], TEMP: []}

for letter, x_col, y_col, title in PANELS:
    x_key = DN if x_col == DATE else x_col
    pair = nw.dropna(subset=[x_key, y_col])

    x = pair[x_key].to_numpy(float)
    y = pair[y_col].to_numpy(float)
    dates = pair[DN].to_numpy(float)

    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        raise ValueError(f"Panel {letter}: insufficient or constant data.")

    rho, p = spearmanr(x, y)
    trend = None
    extents[y_col].extend([y.min(), y.max()])

    if SHOW_TRENDS and x_col == DATE and y_col in (CH4, TEMP):
        trend = ols_band(x, y, log_y=(y_col == CH4))
        _, _, lower, upper = trend
        extents[y_col].extend([lower.min(), upper.max()])

    data[letter] = (x, y, dates, rho, p, trend)


def padded_limits(values, log=False):
    lo, hi = float(min(values)), float(max(values))
    if log:
        lo, hi = np.log10([lo, hi])
    pad = 0.055 * (hi - lo)
    limits = np.array([lo - pad, hi + pad])
    return 10.0**limits if log else limits


y_limits = {
    key: padded_limits(values, log=(key == CH4))
    for key, values in extents.items()
}


# ============================================================
# 6. ATTACHED PANEL TAB: BOX BOTTOM = PANEL TOP SPINE
# ============================================================
def add_panel_header(ax, letter, title):
    # Fixed physical size in points: tab size does not change with axis limits.
    tab_w, tab_h = 19, 17
    tab = DrawingArea(tab_w, tab_h, 0, 0, clip=False)

    tab.add_artist(
        Rectangle(
            (0, 0), tab_w, tab_h,
            facecolor="white", edgecolor=FRAME, linewidth=FRAME_LW,
        )
    )
    tab.add_artist(
        Text(
            tab_w / 2, tab_h / 2, f"{letter})",
            ha="center", va="center",
            fontsize=FONT["letter"], fontweight="bold", color=BLACK,
        )
    )

    # Align the tab's bottom-left corner with the axes' top-left corner.
    attached = AnnotationBbox(
        tab, (0, 1), xycoords="axes fraction",
        box_alignment=(0, 0), pad=0, frameon=False,
        annotation_clip=False, zorder=10,
    )
    attached.set_clip_on(False)
    ax.add_artist(attached)

    # ax.annotate(
    #     title, xy=(0, 1), xycoords="axes fraction",
    #     xytext=(tab_w + 6, tab_h / 2), textcoords="offset points",
    #     ha="left", va="center",
    #     fontsize=FONT["title"], fontweight="bold", color=BLACK,
    #     annotation_clip=False, clip_on=False, zorder=10,
    # )


# ============================================================
# 7. PLACE STATISTICS BADGES WITHOUT COVERING DATA
# ============================================================
def badge_style(p):
    significant = p < 0.05
    return dict(
        fontsize=FONT["stat"],
        fontweight="bold" if significant else "normal",
        color=BLACK,
        bbox=dict(
            boxstyle="round,pad=0.22",
            facecolor=BADGE_RED_FILL if significant else BADGE_GREY_FILL,
            edgecolor=BADGE_RED_EDGE if significant else BADGE_GREY_EDGE,
            linewidth=0.8, alpha=1.0,
        ),
    )


def place_badge(ax, renderer, x, y, rho, p, band_artist):
    style = badge_style(p)
    text = format_stat(rho, p)
    badge = ax.text(
        0, 0, text, transform=ax.transAxes,
        ha="left", va="top", zorder=8, **style,
    )

    points = ax.transData.transform(np.column_stack([x, y]))
    marker_gap = renderer.points_to_pixels(
        np.sqrt(MARKER_SIZE) / 2 + MARKER_EDGE / 2 + 2
    )
    frame_gap = renderer.points_to_pixels(1.5)

    band_paths = []
    if band_artist is not None:
        transform = band_artist.get_transform()
        band_paths = [
            transform.transform_path(path) for path in band_artist.get_paths()
        ]

    candidates = [
        (0.030, 0.960, "left",   "top",    "upper left"),
        (0.970, 0.960, "right",  "top",    "upper right"),
        (0.030, 0.040, "left",   "bottom", "lower left"),
        (0.970, 0.040, "right",  "bottom", "lower right"),
        (0.500, 0.960, "center", "top",    "upper centre"),
        (0.500, 0.040, "center", "bottom", "lower centre"),
        (0.030, 0.520, "left",   "center", "middle left"),
        (0.970, 0.520, "right",  "center", "middle right"),
    ]

    # Search more positions before using the header fallback.
    for fy in np.linspace(0.85, 0.15, 9):
        for fx, ha in [(0.03, "left"), (0.50, "center"), (0.97, "right")]:
            candidates.append((fx, fy, ha, "center", "inside panel"))

    for fx, fy, ha, va, name in candidates:
        badge.set_position((fx, fy))
        badge.set_ha(ha)
        badge.set_va(va)
        badge.update_bbox_position_size(renderer)
        box = badge.get_bbox_patch().get_window_extent(renderer)

        if not (
            ax.bbox.x0 + frame_gap <= box.x0
            and box.x1 <= ax.bbox.x1 - frame_gap
            and ax.bbox.y0 + frame_gap <= box.y0
            and box.y1 <= ax.bbox.y1 - frame_gap
        ):
            continue

        dx = np.maximum(
            np.maximum(box.x0 - points[:, 0], 0), points[:, 0] - box.x1
        )
        dy = np.maximum(
            np.maximum(box.y0 - points[:, 1], 0), points[:, 1] - box.y1
        )
        if np.any(np.hypot(dx, dy) <= marker_gap):
            continue

        safe_box = Bbox.from_extents(
            box.x0 - frame_gap, box.y0 - frame_gap,
            box.x1 + frame_gap, box.y1 + frame_gap,
        )
        if any(path.intersects_bbox(safe_box, filled=True) for path in band_paths):
            continue

        return name

    # Keep the tab attached. Use a separate line above the title only
    # if the panel has no free space for the statistics badge.
    badge.remove()
    ax.annotate(
        text, xy=(0, 1), xycoords="axes fraction",
        xytext=(2, 21), textcoords="offset points",
        ha="left", va="bottom",
        annotation_clip=False, clip_on=False, zorder=10, **style,
    )
    return "above header"


# ============================================================
# 8. DRAW THE NINE PANELS
# ============================================================
with plt.rc_context(STYLE):
    fig = plt.figure(figsize=FIGSIZE, dpi=150)

    # Space above each axes is reserved for its attached tab/title.
    outer = fig.add_gridspec(
        3, 3,
        left=0.070,
        right=0.985,
        bottom=0.175 if COLOR_BY_DATE else 0.070,
        top=0.943,
        wspace=0.22,
        hspace=0.50,
    )

    pending = []

    for idx, (letter, x_col, y_col, title) in enumerate(PANELS):
        row, col = divmod(idx, 3)
        ax = fig.add_subplot(outer[row, col])

        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(FRAME)
            spine.set_linewidth(FRAME_LW)

        # Explicitly disable major AND minor grids in both directions.
        ax.grid(False, which="both", axis="both")
        ax.tick_params(top=False, right=False, pad=3)

        x, y, dates, rho, p, trend = data[letter]

        if y_col == CH4:
            ax.set_yscale("log")
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(axis="y", which="minor", length=2, width=0.5)
        else:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_ylim(*y_limits[y_col])

        band_artist = None
        if trend is not None:
            grid, fit, lower, upper = trend
            band_artist = ax.fill_between(
                grid, lower, upper,
                facecolor=BAND, edgecolor=BAND, alpha=0.22,
                linewidth=0.6, zorder=1,
            )
            ax.plot(grid, fit, color=TREND, lw=1.65, zorder=2)

        marker_style = dict(
            marker="o", s=MARKER_SIZE,
            edgecolors=FRAME, linewidths=MARKER_EDGE, zorder=4,
        )
        if COLOR_BY_DATE:
            ax.scatter(
                x, y, c=dates, cmap=date_cmap, norm=date_norm, **marker_style
            )
        else:
            ax.scatter(x, y, color=NW_BLUE, **marker_style)

        #ax.set_xlabel(X_LABEL[x_col])
        ax.set_xlabel("" if x_col == DATE and COLOR_BY_DATE else X_LABEL[x_col])
        ax.set_ylabel(Y_LABEL[y_col])

        if x_col == DATE:
            ax.set_xticks(date_tick_nums)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
            ax.set_xlim(*date_limits)
        else:
            ax.margins(x=0.055)
            ax.xaxis.set_major_locator(
                MaxNLocator(nbins=5, integer=True, steps=[1, 2, 2.5, 5, 10])
            )

        add_panel_header(ax, letter, title)
        pending.append((letter, ax, x, y, rho, p, band_artist))

    # --------------------------------------------------------
    # Vertical discrete date legend — earliest date at bottom.
    # Labels mark selected bin edges; each block is one interval.
    # --------------------------------------------------------
# Horizontal discrete date legend, centred below all nine panels.
    if COLOR_BY_DATE:
        legend_width = 0.36
        panel_centre = (outer.left + outer.right) / 2

        cax = fig.add_axes([
            panel_centre - legend_width / 2,  # left
            0.078,                           # bottom
            legend_width,                    # width
            0.016,                           # height
        ])

        # Same discrete colours and date boundaries as the scatter points.
        sm = ScalarMappable(norm=date_norm, cmap=date_cmap)
        tick_indices = np.unique(
            np.rint(np.linspace(0, N_DATE_BANDS, 5)).astype(int)
        )

        cbar = fig.colorbar(
            sm,
            cax=cax,
            orientation="horizontal",
            boundaries=date_edges,
            ticks=date_edges[tick_indices],
            spacing="proportional",
            drawedges=False,
            format=mdates.DateFormatter("%d %b"),
        )

        cbar.ax.minorticks_off()
        cbar.ax.grid(False, which="both", axis="both")
        cbar.ax.xaxis.set_ticks_position("bottom")
        cbar.ax.xaxis.set_label_position("bottom")
        cbar.ax.tick_params(
            axis="x", colors=BLACK, labelsize=FONT["tick"],
            length=3.5, pad=3,
        )
        cbar.set_label(
            f"First-visit date ({year_text})",
            fontsize=FONT["axis"], fontweight="bold",
            color=BLACK, labelpad=4,
        )
        cbar.outline.set_edgecolor(FRAME)
        cbar.outline.set_linewidth(FRAME_LW)

    # Check the actual drawn marker positions and badge dimensions.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    placements = {}

    for letter, ax, x, y, rho, p, band_artist in pending:
        placements[letter] = place_badge(
            ax, renderer, x, y, rho, p, band_artist
        )

    save_opts = dict(facecolor="white", bbox_inches="tight", pad_inches=0.07)

    try:
        fig.savefig(PDF_PATH, format="pdf", **save_opts)
        fig.savefig(PNG_PATH, format="png", dpi=EXPORT_DPI, **save_opts)
        fig.savefig(
            TIF_PATH, format="tiff", dpi=EXPORT_DPI,
            pil_kwargs={"compression": "tiff_lzw"}, **save_opts,
        )
        plt.show()
    finally:
        plt.close(fig)

print(f"Workbook: {WORKBOOK}")
print(f"C1 / NW visits: {len(nw)} | Font: {FONT_FAMILY}")
print("Badge positions:", "; ".join(f"{k}) {v}" for k, v in placements.items()))
print(f"Saved PDF:  {PDF_PATH}")
print(f"Saved PNG:  {PNG_PATH}")
print(f"Saved TIFF: {TIF_PATH}")
