

from io import BytesIO
from pathlib import Path
import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import (
    FixedLocator, LogFormatterMathtext, LogLocator, MaxNLocator, NullLocator,
)
from PIL import Image
from scipy.stats import chi2, theilslopes


# 1. Paths and settings
BASE_DIR = Path(__file__).resolve().parents[1]
WORKBOOK = BASE_DIR / "Data" / "Figure_3_Data.xlsx"
OUTPUT_DIR = BASE_DIR / "figure_outputs"

if not WORKBOOK.is_file():
    raise FileNotFoundError(f"Excel workbook not found:\n{WORKBOOK}")

FONT_DIR = Path(r"C:\Windows\Fonts")
FIGURE_NAME = "Figure_3_nature_style"

WIDTH_MM, HEIGHT_MM = 183, 212
MM_PER_INCH = 25.4
SEED = 42
N_BOOTSTRAP = 2000

SHOW_NW_ELLIPSE = True
SHOW_NS_TRENDS = False  # True: dashed, band-free Theil–Sen lines where q >= 0.05
SALINITY_JITTER = 0.15  # ppt; display only

STAT_FONT_SIZE = 8.2    # statistics text
STAT_EDGE_GAP = 0.012   # axes fraction between the stats block and its border
STAT_SIDE = {           # which border each statistics block sits against
    "a": "right", "b": "left", "c": "right", "d": "left",
    "e": "right", "f": "left", "g": "right", "h": "left",
}

# Column titles: bold text inside a light-grey box.
HEADER_FONT_SIZE = 9.2
HEADER_BOX_FACE = "#EDEDED"
HEADER_BOX_EDGE = "#8A8A8A"

MARKER_SIZE = 26
MARKER_EDGE = 0.55
MARKER_ALPHA = 0.92
EDGE_CLEARANCE_PX = 3.0  # extra gap between any marker and the panel frame

# Same sector colours and marker shapes as Figure 2.
SECTORS = {
    "NW": ("#1175AF", "s"),  # blue square
    "NE": ("#D55E00", "v"),  # orange downward triangle
    "W":  ("#17A431", "o"),  # green circle
    "E":  ("#E51889", "D"),  # magenta diamond
}
MARKER_SCALE = {"s": 0.95, "v": 1.20, "o": 1.10, "D": 0.88}

FIT_COLOR = "#2B2B2B"
BAND_COLOR = "#7A7A7A"

PREDICTORS = (
    ("Salinity", "Salinity", "Salinity (ppt)"),
    ("Moisture", "Moisture", "Sediment moisture (%)"),
    ("Organic P", "Organic P", r"$\mathbf{Organic\ P\ (mg\ kg^{-1})}$"),
    ("Soil temp", "Soil temperature", "Soil temperature (°C)"),
)

GASES = (
    (
        "CH4", "CH4 median", r"$\mathbf{Methane\ Flux\ (CH_4)}$",
        r"$\mathbf{CH_4\ flux\ (µmol\ m^{-2}\ h^{-1})}$",
    ),
    (
        "CO2", "CO2 median", r"$\mathbf{Carbon\ Dioxide\ Flux\ (CO_2)}$",
        r"$\mathbf{CO_2\ flux\ (mmol\ m^{-2}\ h^{-1})}$",
    ),
)

RHO = "Spearman ρ"
Q = "BH q"
CI_LOW = "Bootstrap 95% CI low"
CI_HIGH = "Bootstrap 95% CI high"
RHO_NW = "ρ within NW (n = 11)"
STAT_COLS = [RHO, Q, CI_LOW, CI_HIGH, RHO_NW]


# 2. Read and validate workbook data
def read_clean(excel, sheet, required):
    frame = excel.parse(sheet, header=3).dropna(how="all").copy()
    frame.columns = [str(column).strip() for column in frame.columns]

    if not frame.columns.is_unique:
        raise ValueError(f"{sheet}: duplicate column names after stripping spaces.")

    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise KeyError(
            f"{sheet}: missing columns {missing}\n"
            f"Found: {frame.columns.tolist()}"
        )

    for column in frame.select_dtypes(include=["object", "string"]):
        frame[column] = frame[column].map(
            lambda value: value.strip() if isinstance(value, str) else value
        )
    return frame


value_columns = [
    *(column for column, _, _ in PREDICTORS),
    *(column for _, column, _, _ in GASES),
]

with pd.ExcelFile(WORKBOOK) as excel:
    visits = read_clean(
        excel, "Plot_Visits", ["Campaign", "PlotID", "Cluster", *value_columns]
    )
    associations = read_clean(
        excel, "Table3_Associations", ["Gas", "Predictor", *STAT_COLS]
    )

c1 = visits.loc[visits["Campaign"].eq("C1")].copy()
assert len(c1) == 20, f"Expected 20 C1 rows; found {len(c1)}."
assert c1["PlotID"].notna().all() and c1["PlotID"].is_unique
assert c1["Cluster"].isin(SECTORS).all(), "Unexpected or missing cluster."

c1[value_columns] = c1[value_columns].apply(pd.to_numeric, errors="raise")
assert np.isfinite(c1[value_columns].to_numpy(dtype=float)).all()
assert c1["CH4 median"].gt(0).all(), "CH₄ log axis requires positive medians."

counts = c1["Cluster"].value_counts()
assert counts.get("NW", 0) == 11, "The within-NW workbook statistic uses n = 11."

sector_masks = {
    sector: c1["Cluster"].eq(sector).to_numpy() for sector in SECTORS
}

stats_by_panel = {}
for gas, _, _, _ in GASES:
    for _, predictor, _ in PREDICTORS:
        matches = associations.loc[
            associations["Gas"].eq(gas)
            & associations["Predictor"].eq(predictor),
            STAT_COLS,
        ]
        assert len(matches) == 1, (
            f"Expected one association row for {gas} / {predictor}; "
            f"found {len(matches)}."
        )
        stats = pd.to_numeric(matches.iloc[0], errors="raise")
        assert np.isfinite(stats.to_numpy(dtype=float)).all(), (gas, predictor)
        assert 0 <= stats[Q] <= 1, (gas, predictor, stats[Q])
        stats_by_panel[gas, predictor] = stats


# 3. Fits, ellipses, and statistics formatting
def bootstrap_trend(x, y, log_y, rng):
    fit_y = np.log10(y) if log_y else y
    x_grid = np.linspace(x.min(), x.max(), 160)
    fit = theilslopes(fit_y, x, method="separate")
    fitted = fit.intercept + fit.slope * x_grid

    draws = np.empty((N_BOOTSTRAP, x_grid.size))
    accepted = 0

    while accepted < N_BOOTSTRAP:
        idx = rng.integers(0, len(x), size=len(x))
        xb, yb = x[idx], fit_y[idx]

        if np.ptp(xb) == 0:
            continue

        fit_b = theilslopes(yb, xb, method="separate")
        draws[accepted] = fit_b.intercept + fit_b.slope * x_grid
        accepted += 1

    lower, upper = np.percentile(draws, (2.5, 97.5), axis=0)

    if log_y:
        fitted, lower, upper = (
            np.power(10.0, values) for values in (fitted, lower, upper)
        )

    return x_grid, fitted, lower, upper


def point_trend(x, y, log_y):
    x_grid = np.linspace(x.min(), x.max(), 160)
    fit = theilslopes(np.log10(y) if log_y else y, x, method="separate")
    fitted = fit.intercept + fit.slope * x_grid
    return x_grid, np.power(10.0, fitted) if log_y else fitted


def nw_ellipse(x, y, log_y):
    xy = np.column_stack((x, np.log10(y) if log_y else y))
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(xy, rowvar=False))

    if np.any(eigenvalues <= 0):
        return None

    angle = np.linspace(0, 2 * np.pi, 241)
    circle = np.vstack((np.cos(angle), np.sin(angle)))
    radius = np.sqrt(chi2.ppf(0.68, df=2))

    ex, ey = (
        xy.mean(axis=0)[:, None]
        + radius * eigenvectors @ (np.sqrt(eigenvalues)[:, None] * circle)
    )
    return ex, np.power(10.0, ey) if log_y else ey


def fmt(value):
    return f"{value:.2f}".replace("-", "−")


def stat_text(stats):
    q = stats[Q]

    if q < 0.001:
        q_text = "q < 0.001***"
    else:
        suffix = "**" if q < 0.01 else "*" if q < 0.05 else " n.s."

        # Do not let rounding put the displayed q on the wrong side of a cutoff.
        for decimals in range(3, 17):
            shown = f"{q:.{decimals}f}"
            if all(
                (float(shown) < cutoff) == (q < cutoff)
                for cutoff in (0.001, 0.01, 0.05)
            ):
                break

        q_text = f"q = {shown}{suffix}"

    return (
        f"ρ = {fmt(stats[RHO])} "
        f"[{fmt(stats[CI_LOW])}, {fmt(stats[CI_HIGH])}]\n"
        rf"{q_text} | $\mathrm{{\rho_{{NW}}}}$ = {fmt(stats[RHO_NW])}"
    )


# 4. Times New Roman for text, ticks, and mathematical notation
for font_file in FONT_DIR.glob("times*.ttf"):
    font_manager.fontManager.addfont(str(font_file))

FONT = "Times New Roman"
try:
    for props in ({"weight": "normal"}, {"weight": "bold"}, {"style": "italic"}):
        font_manager.findfont(
            font_manager.FontProperties(family=FONT, **props),
            fallback_to_default=False,
        )
except ValueError:
    FONT = "DejaVu Serif"
    warnings.warn(
        "Times New Roman was not found; using DejaVu Serif. "
        f"Check the font folder: {FONT_DIR}",
        stacklevel=1,
    )

STYLE = {
    "font.family": FONT,
    "font.size": 7,
    "font.weight": "normal",
    "axes.labelsize": 7,
    "axes.labelweight": "bold",
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#222222",
    "axes.grid": False,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.minor.size": 1.7,
    "ytick.minor.size": 1.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.45,
    "ytick.minor.width": 0.45,
    "xtick.top": False,
    "ytick.right": False,
    "mathtext.fontset": "custom",
    "mathtext.default": "regular",
    "mathtext.rm": FONT,
    "mathtext.it": f"{FONT}:style=italic",
    "mathtext.bf": f"{FONT}:weight=bold",
    "mathtext.cal": FONT,
    "mathtext.sf": FONT,
    "mathtext.tt": FONT,
    "mathtext.fallback": None,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}

# Separate generators keep bootstrap draws independent of display jitter.
bootstrap_rng = np.random.default_rng(SEED)
jitter_rng = np.random.default_rng(SEED + 1)
salinity_offsets = jitter_rng.uniform(
    -SALINITY_JITTER, SALINITY_JITTER, size=len(c1)
)


# 5. Rendered-coordinate helpers
def band_pixels(ax, band):
    if band is None:
        return None
    x, lo, hi = band
    return (
        ax.transData.transform(np.column_stack((x, lo))),
        ax.transData.transform(np.column_stack((x, hi))),
    )


def overlaps_band(box, ribbon):
    if ribbon is None:
        return False

    lower, upper = ribbon
    xs = lower[:, 0]
    left = max(box.x0, xs[0])
    right = min(box.x1, xs[-1])

    if left > right:
        return False

    sample = np.r_[left, xs[(xs > left) & (xs < right)], right]
    lo = np.interp(sample, xs, lower[:, 1])
    hi = np.interp(sample, xs, upper[:, 1])
    return np.any((lo <= box.y1) & (hi >= box.y0))


def overlaps_points(box, points, padding):
    area = box.padded(padding)
    return any(area.contains(px, py) for px, py in points)


def fits_inside(box, frame, padding):
    return (
        box.x0 >= frame.x0 + padding
        and box.x1 <= frame.x1 - padding
        and box.y0 >= frame.y0 + padding
        and box.y1 <= frame.y1 - padding
    )


def blocked(box, frame, points, ribbon, obstacles, marker_pad, text_pad):
    padded = box.padded(text_pad)
    return (
        not fits_inside(box, frame, text_pad)
        or overlaps_points(box, points, marker_pad)
        or overlaps_band(padded, ribbon)
        or any(padded.overlaps(other) for other in obstacles)
    )


def snap_letter(ax, letter_artist, renderer):
    # Attach the lettered box directly to the outer top-left corner of the frame.
    letter_artist.set_position((0, 1))
    letter_artist.update_bbox_position_size(renderer)
    box = letter_artist.get_bbox_patch().get_window_extent(renderer)
    frame = ax.bbox

    shift = np.array([frame.x0 - box.x0, frame.y1 - box.y0])
    target = ax.transAxes.transform((0, 1)) + shift
    letter_artist.set_position(ax.transAxes.inverted().transform(target))

    letter_artist.update_bbox_position_size(renderer)
    box = letter_artist.get_bbox_patch().get_window_extent(renderer)
    assert abs(box.x0 - frame.x0) < 0.6 and abs(box.y0 - frame.y1) < 0.6


def place_stats(ax, letter, text, points, ribbon, obstacles, renderer,
                marker_pad, text_pad):
    # The block hugs the requested border; its lines stay left-aligned.
    side = STAT_SIDE[letter]
    STAT_OFFSET = {
        "g": (0.98, 0.25),  # x, y
    }
    ha = "right" if side == "right" else "left"
    sign = -1 if side == "right" else 1
    edge = 1.0 if side == "right" else 0.0
    xs = [edge + sign * (STAT_EDGE_GAP + step) for step in (0, 0.02, 0.04)]

    edge_candidates = [
        (x, y, "top") for x in xs for y in np.linspace(0.97, 0.30, 30)
    ] + [(x, 0.035, "bottom") for x in xs]

    wide_candidates = [
        (x, y, "top")
        for y in np.linspace(0.97, 0.20, 20)
        for x in np.linspace(
            edge + sign * 0.07, edge + sign * 0.66, 16
        )
    ]
    if letter in STAT_OFFSET:
        x, y = STAT_OFFSET[letter]
        text.set(position=(x, y), va="top", ha=ha)
        return text.get_window_extent(renderer)
    for x, y, va in edge_candidates + wide_candidates:
        text.set(position=(x, y), va=va, ha=ha)
        box = text.get_window_extent(renderer)

        if not blocked(box, ax.bbox, points, ribbon, obstacles,
                       marker_pad, text_pad):
            return box

    raise RuntimeError(
        f"No clear statistics position in panel {letter}. "
        "Increase HEIGHT_MM slightly or reduce STAT_FONT_SIZE."
    )


def label_nw(ax, letter, contour, obstacles, points, ribbon, renderer,
             marker_pad, text_pad):
    label = ax.text(
        0, 0, "NW cluster", transform=ax.transAxes,
        ha="left", va="center", fontsize=6, fontstyle="italic",
        color=SECTORS["NW"][0], zorder=6,
    )
    label.set_in_layout(False)

    outline = ax.transData.transform(np.column_stack(contour))
    candidates = []

    for y in np.linspace(0.08, 0.94, 31):
        for x in np.linspace(0.02, 0.86, 31):
            label.set_position((x, y))
            box = label.get_window_extent(renderer)

            if blocked(box, ax.bbox, points, ribbon, obstacles,
                       marker_pad, text_pad):
                continue

            if any(box.padded(text_pad).contains(px, py) for px, py in outline):
                continue

            dx = np.maximum(np.maximum(box.x0 - outline[:, 0], 0),
                            outline[:, 0] - box.x1)
            dy = np.maximum(np.maximum(box.y0 - outline[:, 1], 0),
                            outline[:, 1] - box.y1)
            candidates.append((np.hypot(dx, dy).min(), x, y))

    if candidates:
        _, x, y = min(candidates)
        label.set_position((x, y))
        return True

    label.remove()
    warnings.warn(f"No clear position for the NW cluster label in panel {letter}.")
    return False


def padded_limits(lo, hi, length_px, margin_px, top_px=None):
    top_px = margin_px if top_px is None else top_px
    scale = (hi - lo) / (length_px - margin_px - top_px)
    return lo - margin_px * scale, hi + top_px * scale


# 6. Build Figure 3
with mpl.rc_context(STYLE):
    fig = plt.figure(
        figsize=(WIDTH_MM / MM_PER_INCH, HEIGHT_MM / MM_PER_INCH),
        dpi=300,
        layout="constrained",
    )
    fig.get_layout_engine().set(
        w_pad=0.02, h_pad=0.012, wspace=0.0, hspace=0.0
    )

    grid = fig.add_gridspec(
        6, 4,
        width_ratios=(0.030, 1, 0.034, 1),
        height_ratios=(0.120, 0.060, 1, 1, 1, 1),
        hspace=0.0, wspace=0.0,
    )
    axes = np.empty((4, 2), dtype=object)
    panels = []
    header_texts = []

    legend_ax = fig.add_subplot(grid[1, :])
    legend_ax.set_axis_off()
    handles = [
        Line2D(
            [], [], linestyle="none", marker=marker,
            markersize=np.sqrt(MARKER_SIZE * MARKER_SCALE[marker]),
            markerfacecolor=color, markeredgecolor="white",
            markeredgewidth=MARKER_EDGE, alpha=MARKER_ALPHA,
            label=f"{sector} (n = {counts.get(sector, 0)})",
        )
        for sector, (color, marker) in SECTORS.items()
    ]
    legend = legend_ax.legend(
        handles=handles, loc="center", ncol=4, frameon=False,
        handletextpad=0.30, columnspacing=1.5, borderaxespad=0,
        prop={"weight": "bold", "size": 7},
    )

    for col, (_, _, header, y_label) in enumerate(GASES):
        grid_col = 2 * col + 1

        header_ax = fig.add_subplot(grid[0, grid_col])
        header_ax.set_axis_off()
        header_texts.append(header_ax.text(
            0.5, 0.5, header, transform=header_ax.transAxes,
            ha="center", va="center", fontsize=HEADER_FONT_SIZE,
            fontweight="bold",
            bbox=dict(
                boxstyle="square,pad=0.26", facecolor=HEADER_BOX_FACE,
                edgecolor=HEADER_BOX_EDGE, linewidth=0.6,
            ),
        ))

        label_ax = fig.add_subplot(grid[2:, grid_col - 1])
        label_ax.set_axis_off()
        label_ax.text(
            0.5, 0.5, y_label, transform=label_ax.transAxes,
            ha="center", va="center", rotation=90, fontsize=7.5,
            fontweight="bold",
        )

    for row, (x_col, predictor, x_label) in enumerate(PREDICTORS):
        x = c1[x_col].to_numpy(dtype=float)
        x_display = x + salinity_offsets if predictor == "Salinity" else x

        for col, (gas, y_col, _, _) in enumerate(GASES):
            ax = fig.add_subplot(
                grid[row + 2, 2 * col + 1],
                sharex=axes[row, 0] if col else None,
                sharey=axes[0, col] if row else None,
            )
            axes[row, col] = ax
            y = c1[y_col].to_numpy(dtype=float)
            log_y = gas == "CH4"
            stats = stats_by_panel[gas, predictor]
            letter = "abcdefgh"[row + 4 * col]

            ax.set_xlabel(x_label, labelpad=1.5, fontweight="bold")
            ax.tick_params(axis="both", which="major", pad=2)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.grid(False, which="both")

            if log_y:
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
                ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
                ax.yaxis.set_minor_locator(
                    LogLocator(base=10, subs=np.arange(2, 10), numticks=20)
                )
            else:
                ax.axhline(
                    0, color="black", linestyle=":", linewidth=0.7,
                    alpha=0.30, zorder=0,
                )
                ax.yaxis.set_minor_locator(NullLocator())

            contour = None
            if SHOW_NW_ELLIPSE:
                nw = sector_masks["NW"]
                contour = nw_ellipse(x[nw], y[nw], log_y)

                if contour is not None:
                    ax.fill(
                        *contour, facecolor=SECTORS["NW"][0],
                        alpha=0.06, edgecolor="none", zorder=1,
                    )

            band = None
            if stats[Q] < 0.05:
                x_grid, fitted, lower, upper = bootstrap_trend(
                    x, y, log_y, bootstrap_rng
                )
                ax.fill_between(
                    x_grid, lower, upper, color=BAND_COLOR,
                    alpha=0.20, linewidth=0, zorder=2,
                )
                ax.plot(x_grid, fitted, color=FIT_COLOR, lw=1.0, zorder=3)
                band = (x_grid, np.minimum(lower, fitted),
                        np.maximum(upper, fitted))
            elif SHOW_NS_TRENDS:
                x_grid, fitted = point_trend(x, y, log_y)
                ax.plot(
                    x_grid, fitted, color=FIT_COLOR, lw=0.9,
                    linestyle=(0, (4, 2)), alpha=0.75, zorder=3,
                )

            if contour is not None:
                ax.plot(
                    *contour, color=SECTORS["NW"][0], linestyle="--",
                    linewidth=0.8, alpha=0.75, zorder=3.5,
                )

            for sector, (color, marker) in SECTORS.items():
                mask = sector_masks[sector]
                ax.scatter(
                    x_display[mask], y[mask],
                    s=MARKER_SIZE * MARKER_SCALE[marker], marker=marker,
                    facecolors=color, edgecolors="white",
                    linewidths=MARKER_EDGE, alpha=MARKER_ALPHA, zorder=4,
                )

            # Created before layout so constrained layout reserves its space.
            letter_artist = ax.text(
                0, 1, letter, transform=ax.transAxes,
                ha="left", va="bottom", fontsize=8, fontweight="bold",
                clip_on=False, zorder=8,
                bbox=dict(
                    boxstyle="square,pad=0.22", facecolor="white",
                    edgecolor="#222222", linewidth=0.75,
                ),
            )

            text = ax.text(
                STAT_EDGE_GAP, 0.97, stat_text(stats), transform=ax.transAxes,
                ha="left", va="top", multialignment="left",
                fontsize=STAT_FONT_SIZE, linespacing=1.18, zorder=5,
            )
            text.set_in_layout(False)
            panels.append((
                ax, letter, x_display, y, text, band, contour, letter_artist,
            ))

    # 7. Freeze the compact layout, then set limits from rendered sizes
    fig.canvas.draw()
    fig.set_layout_engine("none")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    radius_px = max(
        (np.sqrt(MARKER_SIZE * scale) + MARKER_EDGE) / 2
        for scale in MARKER_SCALE.values()
    ) * fig.dpi / 72
    clear_px = radius_px + EDGE_CLEARANCE_PX

    ref = axes[0, 0].bbox
    width_px, height_px = ref.width, ref.height

    # Reserve a clear band above the data so each statistics block can sit
    # against its border without covering any marker.
    stat_height_px = max(
        panel[4].get_window_extent(renderer).height for panel in panels
    )
    top_clear_px = clear_px + stat_height_px + 0.045 * height_px

    for row in range(4):
        values = []
        for ax, _, x_display, _, _, _, contour, _ in (
            p for p in panels if p[0] in axes[row]
        ):
            values.append(x_display)
            if contour is not None:
                values.append(contour[0])
        values = np.concatenate(values)
        axes[row, 0].set_xlim(
            *padded_limits(values.min(), values.max(), width_px, clear_px)
        )

    for col, (gas, *_) in enumerate(GASES):
        log_y = gas == "CH4"
        transform = np.log10 if log_y else (lambda v: v)
        values = []
        for ax, _, _, y, _, _, contour, _ in (
            p for p in panels if p[0] in axes[:, col]
        ):
            values.append(transform(y))
            if contour is not None:
                values.append(transform(contour[1]))
        values = np.concatenate(values)

        low, high = values.min(), values.max()
        if not log_y:
            low = min(low, 0.0)  # keep the zero reference visible

        low, high = padded_limits(
            low, high, height_px, clear_px, top_clear_px
        )
        axes[0, col].set_ylim(
            (10 ** low, 10 ** high) if log_y else (low, high)
        )

        if not log_y:
            top = axes[0, col].get_ylim()[1]
            axes[0, col].yaxis.set_major_locator(
                FixedLocator([v for v in range(0, 61, 10) if v <= top])
            )

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    marker_pad = radius_px + 1.0
    text_pad = 0.8 * fig.dpi / 72
    missing_labels = []

    for ax, letter, x_display, y, text, band, contour, letter_artist in panels:
        points = ax.transData.transform(np.column_stack((x_display, y)))
        ribbon = band_pixels(ax, band)

        snap_letter(ax, letter_artist, renderer)
        stat_box = place_stats(
            ax, letter, text, points, ribbon, [], renderer,
            marker_pad, text_pad,
        )

        if contour is not None and not label_nw(
            ax, letter, contour, [stat_box], points, ribbon,
            renderer, marker_pad, text_pad,
        ):
            missing_labels.append(letter)

    assert not missing_labels, (
        f"NW label could not be placed in panels {missing_labels}. "
        "Increase HEIGHT_MM slightly or move the label manually."
    )

    # 8. Validate that no marker touches a frame and panels do not collide
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    for ax, letter, x_display, y, *_ in panels:
        points = ax.transData.transform(np.column_stack((x_display, y)))
        frame = ax.bbox
        clearance = np.min(np.column_stack((
            points[:, 0] - frame.x0, frame.x1 - points[:, 0],
            points[:, 1] - frame.y0, frame.y1 - points[:, 1],
        )), axis=1)
        assert np.all(clearance >= radius_px + 1.0), (
            f"Panel {letter}: a marker touches the frame."
        )

    panel_boxes = [ax.get_tightbbox(renderer) for ax in axes.flat]
    for i, first in enumerate(panel_boxes):
        for second in panel_boxes[i + 1:]:
            assert not first.overlaps(second), (
                "Adjacent panel decorations overlap. Increase HEIGHT_MM slightly."
            )

    header_boxes = []
    for header_text in header_texts:
        header_text.update_bbox_position_size(renderer)
        header_boxes.append(header_text.get_bbox_patch().get_window_extent(renderer))

    legend_box = legend.get_window_extent(renderer)
    for box in header_boxes:
        assert box.y0 > legend_box.y1, "A column title overlaps the legend."
        assert box.x0 >= 0 and box.x1 <= fig.bbox.width, "A column title is clipped."
        assert box.y1 <= fig.bbox.height, "A column title is clipped."

    stat_gaps = []
    for ax, letter, _x, _y, text, *_ in panels:
        box = text.get_window_extent(renderer)
        gap_px = (
            ax.bbox.x1 - box.x1 if STAT_SIDE[letter] == "right"
            else box.x0 - ax.bbox.x0
        )
        stat_gaps.append(
            f"{letter} ({STAT_SIDE[letter]}): {gap_px / fig.dpi * MM_PER_INCH:.2f} mm"
        )
    print("Stats-to-border gap:", " | ".join(stat_gaps))

    # 9. Export: vector PDF, 300 dpi PNG, and 600 dpi LZW TIFF
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for extension, dpi in (("pdf", None), ("png", 300), ("tif", 600)):
        output_path = OUTPUT_DIR / f"{FIGURE_NAME}.{extension}"
        options = {
            "format": "tiff" if extension == "tif" else extension,
            "facecolor": "white",
            "bbox_inches": "tight",
            "pad_inches": 0.04,
        }

        if dpi is not None:
            options["dpi"] = dpi
        if extension == "tif":
            options["pil_kwargs"] = {"compression": "tiff_lzw"}

        with BytesIO() as buffer:
            fig.savefig(buffer, **options)
            payload = buffer.getvalue()

        details = ""
        if dpi is not None:
            with Image.open(BytesIO(payload)) as image:
                px_w, px_h = image.size
                dpi_x, dpi_y = image.info.get("dpi", (dpi, dpi))
            details = (
                f" | {px_w} × {px_h} px"
                f" | {px_w / dpi_x * MM_PER_INCH:.2f} × "
                f"{px_h / dpi_y * MM_PER_INCH:.2f} mm"
                f" | {dpi} dpi"
            )

        try:
            output_path.write_bytes(payload)
        except OSError as exc:
            raise OSError(
                f"Could not write:\n{output_path}\n"
                "Check that the folder is writable and the file is not open."
            ) from exc

        print(f"Saved: {output_path}{details}")

    print(f"Nominal canvas: {WIDTH_MM} × {HEIGHT_MM} mm | Font: {FONT}")
    plt.show()
