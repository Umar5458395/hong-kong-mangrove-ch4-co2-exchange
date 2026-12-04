

from io import BytesIO
from pathlib import Path
import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import (
    FixedLocator, LogFormatterMathtext, LogLocator, MaxNLocator, NullLocator,
)
from matplotlib.transforms import ScaledTranslation
from PIL import Image
from scipy.stats import rankdata


# 1. Paths and figure settings
BASE_DIR = Path(__file__).resolve().parents[1]
WORKBOOK = BASE_DIR / "Data" / "Figure_4_Data.xlsx"
OUTPUT_DIR = BASE_DIR / "figure_outputs"

if not WORKBOOK.is_file():
    raise FileNotFoundError(f"Excel workbook not found:\n{WORKBOOK}")
FONT_DIR = Path(r"C:\Windows\Fonts")

WIDTH_MM, HEIGHT_MM = 183, 200
MM_PER_INCH = 25.4
ORGANIC_P_TOP = 3100
SEED = 42

SHOW_KW = True
KW_FONT_SIZE = 7.4       # "KW: Holm p" text inside panels b–f
KW_COLOR = "black"
N_PERMUTATIONS = 19_999

ROW_GAP_RATIO = 0.06     # vertical gap between the b–d row and the e–f row

MARKER_SIZE = 24
MARKER_EDGE = 0.55
MARKER_ALPHA = 0.95
EDGE_CLEARANCE_PX = 3.0  # extra gap between any marker and the panel frame

# Same cluster colours and marker shapes as Figure 3.
REGIONS = {
    "NW": ("#1175AF", "s"),  # square
    "NE": ("#D55E00", "v"),  # downward triangle
    "W":  ("#17A431", "o"),  # circle
    "E":  ("#E51889", "D"),  # diamond
}
MARKER_SCALE = {"s": 0.95, "v": 1.20, "o": 1.10, "D": 0.88}
REGION_ORDER = list(REGIONS)
NAVY = "#1b4f72"

# Panel a palette: CH4 deep blue, CO2 plum, non-significant intervals amber.
GAS_COLORS = {"CH4": "#0072B2", "CO2": "#7B3FA0"}
GAS_BANDS = {"CH4": "#EAF2FA", "CO2": "#F2ECF8"}  # soft row bands per gas block
NS_LINE_COLOR = "#E69F00"
GAS_HEADINGS = {
    "CH4": r"$\mathbf{CH_4}$ flux",
    "CO2": r"$\mathbf{CO_2}$ flux",
}

# Shaded key box (panels b–f)
KEY_FACE = "#EEF3F8"
KEY_EDGE = "#9FB2C6"
KEY_FONT_SIZE = 7.2


# Plot_Visits column, stored cluster median column, title, y-axis label
OUTCOMES = (
    ("Salinity", "Salinity (median)", "Salinity", "ppt"),
    ("Moisture", "Moisture (median)", "Sediment moisture", "%"),
    (
        "Organic P", "Organic P (median)", "Organic P",
        r"$\mathbf{mg\ kg^{-1}}$",
    ),
    (
        "CH4 median", "CH4 (median of plot medians)",
        r"$\mathbf{CH_4}$ flux", r"$\mathbf{µmol\ m^{-2}\ h^{-1}}$",
    ),
    (
        "CO2 median", "CO2 (median of plot medians)",
        r"$\mathbf{CO_2}$ flux", r"$\mathbf{mmol\ m^{-2}\ h^{-1}}$",
    ),
)

PREDICTOR_ORDER = (
    "Salinity", "Moisture", "Organic P", "Reactive P",
    "Soil temperature", "Total carbon", "Tide t0",
)

RHO = "Spearman ρ"
RHO_NW = "ρ within NW (n = 11)"
CI_LOW = "Bootstrap 95% CI low"
CI_HIGH = "Bootstrap 95% CI high"
BH_Q = "BH q"

FOREST_COLUMNS = [RHO, RHO_NW, CI_LOW, CI_HIGH, BH_Q]
OUTCOME_COLUMNS = [item[0] for item in OUTCOMES]
STORED_COLUMNS = [item[1] for item in OUTCOMES]


# 2. Read and verify workbook values
def read_sheet(excel, sheet, required):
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


def validate_numeric(frame, columns, sheet):
    frame[columns] = frame[columns].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame[columns].to_numpy(dtype=float)).all():
        raise ValueError(f"{sheet}: missing or non-finite numeric values.")


with pd.ExcelFile(WORKBOOK) as excel:
    visits = read_sheet(
        excel, "Plot_Visits",
        ["Campaign", "PlotID", "Cluster", *OUTCOME_COLUMNS],
    )
    associations = read_sheet(
        excel, "Table3_Associations",
        ["Gas", "Predictor", "n", *FOREST_COLUMNS],
    )
    cluster = read_sheet(
        excel, "Cluster_Analysis",
        ["Cluster", "Plots", *STORED_COLUMNS],
    )

c1 = visits.loc[visits["Campaign"].eq("C1")].copy()
assert len(c1) == 20, f"Expected 20 C1 plots; found {len(c1)}."
assert c1["PlotID"].notna().all() and c1["PlotID"].is_unique
assert c1["Cluster"].isin(REGION_ORDER).all(), "Unexpected or missing cluster."

validate_numeric(c1, OUTCOME_COLUMNS, "Plot_Visits")
assert c1["CH4 median"].gt(0).all(), "The CH₄ log axis requires positive values."
assert c1["Organic P"].ge(0).all(), "Panel d assumes nonnegative Organic P."

counts = c1["Cluster"].value_counts().reindex(REGION_ORDER, fill_value=0)
assert counts.gt(0).all() and counts["NW"] == 11

validate_numeric(cluster, ["Plots", *STORED_COLUMNS], "Cluster_Analysis")
assert cluster["Cluster"].is_unique and set(cluster["Cluster"]) == set(REGION_ORDER)
cluster = cluster.set_index("Cluster").loc[REGION_ORDER]
assert np.array_equal(
    cluster["Plots"].to_numpy(), counts.to_numpy()
), "Stored cluster counts differ from Plot_Visits."

groups = {
    column: [
        c1.loc[c1["Cluster"].eq(region), column].to_numpy(dtype=float)
        for region in REGION_ORDER
    ]
    for column in OUTCOME_COLUMNS
}

for column, stored_column, _, _ in OUTCOMES:
    calculated = np.array([np.median(values) for values in groups[column]])
    stored = cluster[stored_column].to_numpy(dtype=float)

    if not np.allclose(calculated, stored, atol=1e-8, rtol=1e-8):
        raise ValueError(
            f"{column}: stored cluster medians differ from the C1 medians.\n"
            f"Stored: {stored}\nCalculated: {calculated}"
        )

expected_pairs = pd.MultiIndex.from_product(
    [list(GAS_COLORS), PREDICTOR_ORDER], names=["Gas", "Predictor"]
)
forest = associations.loc[associations["Gas"].isin(GAS_COLORS)].copy()
assert not forest.duplicated(["Gas", "Predictor"]).any()

seen_pairs = pd.MultiIndex.from_frame(forest[["Gas", "Predictor"]])
assert set(seen_pairs) == set(expected_pairs), (
    f"Missing pairs: {expected_pairs.difference(seen_pairs).tolist()}\n"
    f"Unexpected pairs: {seen_pairs.difference(expected_pairs).tolist()}"
)

forest = forest.set_index(["Gas", "Predictor"]).loc[expected_pairs].reset_index()
validate_numeric(forest, ["n", *FOREST_COLUMNS], "Table3_Associations")
assert forest["n"].eq(len(c1)).all()
assert forest[[RHO, RHO_NW, CI_LOW, CI_HIGH]].abs().le(1).all().all()
assert forest[CI_LOW].le(forest[CI_HIGH]).all()
assert forest[BH_Q].between(0, 1).all()

forest["CI_excludes_zero"] = forest[CI_LOW].gt(0) | forest[CI_HIGH].lt(0)


# 3. Optional exploratory regional statistics
def permutation_kw(samples, permutations):
    sizes = np.array([len(sample) for sample in samples])
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    ranks = rankdata(np.concatenate(samples), method="average")

    def score(rank_array):
        rank_sums = np.add.reduceat(rank_array, starts, axis=-1)
        return np.sum(rank_sums**2 / sizes, axis=-1)

    observed = score(ranks)
    null_scores = score(ranks[permutations])
    extreme = np.count_nonzero(null_scores >= observed - 1e-10)
    return (extreme + 1) / (len(permutations) + 1)


def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    adjusted[order] = np.minimum(
        np.maximum.accumulate(
            (len(p_values) - np.arange(len(p_values))) * p_values[order]
        ),
        1,
    )
    return adjusted


kw_adjusted = {}
if SHOW_KW:
    perm_rng = np.random.default_rng(SEED + 1)
    permutations = np.array([
        perm_rng.permutation(len(c1)) for _ in range(N_PERMUTATIONS)
    ])

    raw_p = [permutation_kw(groups[col], permutations) for col in OUTCOME_COLUMNS]
    adjusted_p = holm_adjust(raw_p)
    kw_adjusted = dict(zip(OUTCOME_COLUMNS, adjusted_p))

    print(pd.DataFrame({
        "Outcome": OUTCOME_COLUMNS,
        "Permutation p": raw_p,
        "Holm-adjusted p": adjusted_p,
    }).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()


# 4. Times New Roman and four-sided frames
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
    "axes.titlesize": 7.5,
    "axes.labelsize": 7.5,
    "axes.labelweight": "bold",
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#222222",
    "axes.spines.left": True,
    "axes.spines.bottom": True,
    "axes.spines.right": True,
    "axes.spines.top": True,
    "axes.grid": False,
    "axes.unicode_minus": True,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.visible": False,
    "ytick.minor.visible": False,
    "xtick.top": False,
    "ytick.right": False,
    "mathtext.fontset": "custom",
    "mathtext.default": "regular",
    "mathtext.rm": FONT,
    "mathtext.it": f"{FONT}:style=italic",
    "mathtext.bf": f"{FONT}:weight=bold",
    "mathtext.sf": FONT,
    "mathtext.tt": FONT,
    "mathtext.cal": FONT,
    "mathtext.fallback": None,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}

panel_labels = []  # (ax, boxed-letter artist, title artist)



def add_panel_label(ax, letter, title):
    """Boxed letter on the outer top-left corner of the frame, title beside it."""
    letter_artist = ax.text(
        0, 1, letter, transform=ax.transAxes,
        ha="left", va="bottom", fontsize=8, fontweight="bold",
        clip_on=False, zorder=8,
        bbox=dict(
            boxstyle="square,pad=0.22", facecolor="white",
            edgecolor="#222222", linewidth=0.75,
        ),
    )
    title_artist = ax.annotate(
        title, xy=(1, 0.5), xycoords=letter_artist,
        xytext=(5, 0), textcoords="offset points",
        ha="left", va="center", fontsize=7.5, fontweight="bold",
        annotation_clip=False,
    )
    panel_labels.append((ax, letter_artist, title_artist))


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


def q_stars(q):
    if q < 0.001:
        return "***"
    if q < 0.01:
        return "**"
    if q < 0.05:
        return "*"
    return ""


def rho_label(rho, q):
    return f"ρ = {rho:.2f}{q_stars(q)}".replace("-", "−")


def kw_label(p):
    return "KW: Holm p < 0.001" if p < 0.001 else f"KW: Holm p = {p:.3f}"


def padded_limits(lo, hi, length_px, bottom_px, top_px):
    scale = (hi - lo) / (length_px - bottom_px - top_px)
    return lo - bottom_px * scale, hi + top_px * scale


# 5. Panel a: forest plot
def add_gas_brackets(ax, y):
    """Place brackets and gas labels outside the predictor tick labels."""
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()

    tick_left = min(
        label.get_window_extent(renderer).x0
        for label in ax.get_yticklabels()
        if label.get_visible() and label.get_text()
    )
    pixel_per_pt = ax.figure.dpi / 72
    bracket_offset = (ax.bbox.x0 - tick_left) / pixel_per_pt + 5.0

    n = len(PREDICTOR_ORDER)
    for gas, first, last in (
        ("CH4", 0, n - 1),
        ("CO2", n, 2 * n - 1),
    ):
        lo, hi = y[first] - 0.39, y[last] + 0.39
        color = GAS_COLORS[gas]
        base = ax.get_yaxis_transform()

        bracket_transform = base + ScaledTranslation(
            -bracket_offset / 72, 0, ax.figure.dpi_scale_trans
        )
        cap_transform = base + ScaledTranslation(
            -(bracket_offset + 4.0) / 72, 0, ax.figure.dpi_scale_trans
        )

        ax.plot(
            [0, 0], [lo, hi], transform=bracket_transform,
            color=color, lw=1.0, clip_on=False, zorder=6,
        )
        for endpoint in (lo, hi):
            ax.annotate(
                "", xy=(0, endpoint), xycoords=bracket_transform,
                xytext=(0, endpoint), textcoords=cap_transform,
                arrowprops=dict(
                    arrowstyle="-", color=color, lw=1.0, shrinkA=0, shrinkB=0
                ),
                annotation_clip=False,
            )

        ax.annotate(
            GAS_HEADINGS[gas],
            xy=(0, (lo + hi) / 2), xycoords=bracket_transform,
            xytext=(-8, 0), textcoords="offset points",
            rotation=90, ha="center", va="center",
            fontsize=8.5, fontweight="bold", color=color,
            annotation_clip=False,
        )


def draw_forest(ax):
    n = len(PREDICTOR_ORDER)
    y = np.arange(len(forest), dtype=float)
    y[n:] += 0.85

    all_y = y - 0.10
    nw_y = y + 0.16  # Below the CI on the inverted y-axis.
    cap_half_height = 0.095
    rho_annotations = []

    for idx, row in forest.iterrows():
        gas_color = GAS_COLORS[row["Gas"]]

        if idx % n % 2 == 0:
            ax.axhspan(
                y[idx] - 0.49, y[idx] + 0.49,
                facecolor=GAS_BANDS[row["Gas"]], edgecolor="none", zorder=0,
            )

        excludes_zero = bool(row["CI_excludes_zero"])
        color = gas_color if excludes_zero else NS_LINE_COLOR

        ax.plot(
            [row[RHO], row[RHO_NW]], [all_y[idx], nw_y[idx]],
            color="#AAB4BB", lw=0.65, zorder=2,
        )

        # Draw endpoints directly; stored CIs are never symmetrized.
        ax.hlines(
            all_y[idx], row[CI_LOW], row[CI_HIGH],
            color=color, linewidth=1.25, zorder=3,
        )
        ax.vlines(
            [row[CI_LOW], row[CI_HIGH]],
            all_y[idx] - cap_half_height, all_y[idx] + cap_half_height,
            color=color, linewidth=1.0, zorder=3,
        )

        # All-plot estimates are filled; NW-only estimates stay open.
        ax.scatter(
            row[RHO], all_y[idx], s=26,
            facecolors=color, edgecolors="white", linewidths=0.6, zorder=5,
        )
        ax.scatter(
            row[RHO_NW], nw_y[idx], s=15,
            facecolors="white", edgecolors="#303030",
            linewidths=0.8, zorder=5,
        )

        if row[BH_Q] < 0.05:
            text = ax.annotate(
                rho_label(row[RHO], row[BH_Q]),
                xy=(row[RHO], all_y[idx]),
                xytext=(0, 3.8), textcoords="offset points",
                ha="center", va="bottom",
                fontsize=6.5, fontweight="bold", color=gas_color,
                zorder=7,
            )
            rho_annotations.append(text)

    ax.axvline(0, color="#555555", lw=0.75, ls=(0, (3, 3)), zorder=1)
    ax.axhline(
        (y[n - 1] + y[n]) / 2,
        color="#8E9AA6", lw=0.6, ls=(0, (3, 3)), zorder=1,
    )

    pretty = {"Tide t0": r"Tide $\mathbf{t_0}$"}
    ax.set_yticks(
        y, [pretty.get(p, p) for p in forest["Predictor"]], fontweight="bold",
    )
    ax.tick_params(axis="y", length=2.5, pad=3)
    ax.set_ylim(y[-1] + 0.59, y[0] - 0.85)
    ax.set_xlim(-1.04, 1.04)
    ax.xaxis.set_major_locator(FixedLocator(np.linspace(-1, 1, 9)))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Spearman ρ", labelpad=2)
    add_panel_label(ax, "a", "All-plot and NW associations")

    handles = [
        Line2D(
            [], [], marker="o", linestyle="none", markersize=4.8,
            markerfacecolor="#46545B", markeredgecolor="white",
            markeredgewidth=0.5, label="All plots: CI excludes 0",
        ),
        Line2D(
            [], [], marker="o", linestyle="none", markersize=4.8,
            markerfacecolor=NS_LINE_COLOR, markeredgecolor="white",
            markeredgewidth=0.5, label="All plots: CI includes 0",
        ),
        Line2D(
            [], [], marker="o", linestyle="none", markersize=4.0,
            markerfacecolor="white", markeredgecolor="#303030",
            markeredgewidth=0.8, label="NW only",
        ),
    ]

    legend = ax.legend(
        handles=handles,
        loc="lower right", bbox_to_anchor=(1.0, 1.012),
        ncol=3, frameon=False, fontsize=6.4,
        prop={"weight": "bold", "size": 6.4},
        handlelength=1, handletextpad=0.35,
        columnspacing=0.8, borderaxespad=0,
    )
    return y, rho_annotations, legend


# 6. Panels b–f: box summaries and individual observations
jitter_rng = np.random.default_rng(SEED)
jitter_by_region = {
    region: jitter_rng.uniform(-0.15, 0.15, size=int(counts[region]))
    for region in REGION_ORDER
}
off_scale_records = []


def draw_regional(ax, specification, letter):
    column, stored_column, title, unit = specification
    samples = groups[column]
    box_width = 0.49
    off_scale = []

    for position, (region, values) in enumerate(zip(REGION_ORDER, samples)):
        color, marker = REGIONS[region]
        median = float(cluster.loc[region, stored_column])
        q1, q3 = np.percentile(values, [25, 75])
        x = position + jitter_by_region[region]
        left, right = position - box_width / 2, position + box_width / 2

        if len(values) >= 5:
            ax.boxplot(
                [values], positions=[position], widths=box_width,
                whis=1.5, patch_artist=True, showfliers=False,
                manage_ticks=False, zorder=2,
                boxprops={
                    "facecolor": to_rgba(color, 0.25),
                    "edgecolor": NAVY,
                    "linewidth": 0.9,
                },
                whiskerprops={"color": NAVY, "linewidth": 0.75},
                capprops={"color": NAVY, "linewidth": 0.75},
                medianprops={
                    "color": NAVY, "linewidth": 1.35, "linestyle": "-",
                },
            )
        else:
            ax.add_patch(Rectangle(
                (left, q1), box_width, q3 - q1,
                facecolor=to_rgba(color, 0.22),
                edgecolor=to_rgba(color, 0.80),
                linewidth=0.75, zorder=2,
            ))
            ax.hlines(
                median, left, right, color=color,
                linewidth=1.4, linestyles="solid", zorder=3,
            )

        keep = np.ones(len(values), dtype=bool)
        if column == "Organic P":
            keep = values <= ORGANIC_P_TOP
            for value in values[~keep]:
                off_scale.append((position, value, color))
                off_scale_records.append((region, value))

        ax.scatter(
            x[keep], values[keep],
            s=MARKER_SIZE * MARKER_SCALE[marker], marker=marker,
            facecolors=color, edgecolors="white", linewidths=MARKER_EDGE,
            alpha=MARKER_ALPHA, zorder=4,
        )

    ax.set_xlim(-0.55, len(REGION_ORDER) - 0.45)
    ax.set_xticks(
        range(len(REGION_ORDER)),
        [f"{region}\n(n = {counts[region]})" for region in REGION_ORDER],
    )
    ax.tick_params(axis="x", pad=2)
    ax.set_ylabel(unit, labelpad=2)
    ax.grid(False)  # no horizontal (or vertical) grid lines
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())

    if column == "Organic P":
        ax.yaxis.set_major_locator(FixedLocator(np.arange(0, 3001, 500)))
    elif column == "CH4 median":
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
        ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))

    for position, value, color in off_scale:
        ax.annotate(
            f"↑ {value:g}", xy=(position, 0.975),
            xycoords=ax.get_xaxis_transform(),
            ha="center", va="top",
            fontsize=6.8, fontweight="bold", color=color, zorder=6,
        )

    kw_text = None
    if SHOW_KW:
        label = kw_label(kw_adjusted[column])
        if column == "Organic P":
            ax.set_title(
                label, loc="right", fontsize=KW_FONT_SIZE, color=KW_COLOR,
                pad=4,
            )
        else:
            kw_text = ax.text(
                0.97, 0.97, label, transform=ax.transAxes,
                ha="right", va="top", fontsize=KW_FONT_SIZE, color=KW_COLOR,
            )
            kw_text.set_in_layout(False)

    add_panel_label(ax, letter, "")
    return kw_text


def draw_key(ax):
    """Shaded key box for panels b–f, placed in the otherwise empty grid cell."""
    ax.set_axis_off()
    navy = NAVY
    handles = [
        Rectangle((0, 0), 1, 1, facecolor=to_rgba("#8FA9BC", 0.35),
                  edgecolor=navy, linewidth=0.9),
        Line2D([], [], color=navy, linewidth=1.6),
        Line2D([], [], color=navy, linewidth=0.8, marker="_",
               markersize=6, markeredgewidth=0.9),
        Line2D([], [], linestyle="none", marker="o", markersize=4.6,
               markerfacecolor="#808080", markeredgecolor="white",
               markeredgewidth=0.5),
        Line2D([], [], linestyle="none", marker=r"$\uparrow$",
               markersize=7, color="#555555"),
    ]
    labels = [
        "Box: 25th–75th percentile",
        "Line: median",
        "Whiskers: 1.5 × IQR (n ≥ 5)",
        "Symbols: individual plots",
        "Arrow: off-scale value",
    ]
    if SHOW_KW:
        handles.append(Line2D([], [], linestyle="none"))
        labels.append("KW: permutation Kruskal–Wallis,\nHolm-adjusted p")

    ax.legend(
        handles, labels, loc="center", bbox_to_anchor=(0.5, 0.5),
        frameon=True, fancybox=True, framealpha=1.0,
        facecolor=KEY_FACE, edgecolor=KEY_EDGE,
        borderpad=0.9, fontsize=KEY_FONT_SIZE,
        handlelength=1.5, handletextpad=0.6, labelspacing=0.75,
        borderaxespad=0,
        title="Panels b–f",
        title_fontproperties={"weight": "bold", "size": KEY_FONT_SIZE + 0.8},
        alignment="left",
    ).get_frame().set_linewidth(0.8)


# 7. Assemble Figure 4
with mpl.rc_context(STYLE):
    fig = plt.figure(
        figsize=(WIDTH_MM / MM_PER_INCH, HEIGHT_MM / MM_PER_INCH),
        dpi=300, layout="constrained",
    )
    fig.get_layout_engine().set(
        w_pad=0.03, h_pad=0.05, wspace=0.035, hspace=0.07
    )

    # Row 3 is an empty spacer that opens a clear gap between b–d and e–f.
    outer = fig.add_gridspec(
        4, 1, height_ratios=(2.18, 1, ROW_GAP_RATIO, 1)
    )

    # Left gutter reserves space for the outside CH₄/CO₂ brackets.
    top = outer[0].subgridspec(1, 2, width_ratios=(0.12, 1), wspace=0.0)
    gutter = fig.add_subplot(top[0, 0])
    gutter.set_axis_off()
    forest_ax = fig.add_subplot(top[0, 1])
    forest_y, rho_annotations, forest_legend = draw_forest(forest_ax)

    middle = outer[1].subgridspec(1, 3)
    bottom = outer[3].subgridspec(1, 3)
    regional_axes = (
        [fig.add_subplot(middle[0, i]) for i in range(3)]
        + [fig.add_subplot(bottom[0, i]) for i in range(2)]
    )
    key_ax = fig.add_subplot(bottom[0, 2])
    draw_key(key_ax)

    kw_texts = [
        draw_regional(ax, specification, letter)
        for ax, specification, letter in zip(regional_axes, OUTCOMES, "bcdef")
    ]

    # Freeze layout, then set limits from rendered sizes so that no symbol
    # touches a frame and the KW text has its own clear band.
    fig.canvas.draw()
    fig.set_layout_engine("none")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    radius_px = max(
        (np.sqrt(MARKER_SIZE * scale) + MARKER_EDGE) / 2
        for scale in MARKER_SCALE.values()
    ) * fig.dpi / 72
    clear_px = radius_px + EDGE_CLEARANCE_PX

    for ax, spec, kw_text in zip(regional_axes, OUTCOMES, kw_texts):
        column = spec[0]
        values = np.concatenate(groups[column])
        height_px = ax.bbox.height
        top_px = clear_px
        if kw_text is not None:
            top_px = (
                clear_px + kw_text.get_window_extent(renderer).height
                + 0.035 * height_px
            )

        if column == "Organic P":
            vmin = values.min()
            low = (vmin * height_px - clear_px * ORGANIC_P_TOP) / (
                height_px - clear_px
            )
            ax.set_ylim(low, ORGANIC_P_TOP)
        elif column == "CH4 median":
            lo, hi = np.log10([values.min(), values.max()])
            low, high = padded_limits(lo, hi, height_px, clear_px, top_px)
            ax.set_ylim(10 ** low, 10 ** high)
        else:
            low, high = padded_limits(
                values.min(), values.max(), height_px, clear_px, top_px
            )
            ax.set_ylim(low, high)

    add_gas_brackets(forest_ax, forest_y)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    for ax, letter_artist, _ in panel_labels:
        snap_letter(ax, letter_artist, renderer)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    # 8. Validation
    for ax, spec in zip(regional_axes, OUTCOMES):
        column = spec[0]
        values = np.concatenate(groups[column])
        positions = np.concatenate([
            position + jitter_by_region[region]
            for position, region in enumerate(REGION_ORDER)
        ])
        shown = values <= ORGANIC_P_TOP if column == "Organic P" else slice(None)
        pts = ax.transData.transform(
            np.column_stack((positions[shown], values[shown]))
        )
        frame = ax.bbox
        clearance = np.min(np.column_stack((
            pts[:, 0] - frame.x0, frame.x1 - pts[:, 0],
            pts[:, 1] - frame.y0, frame.y1 - pts[:, 1],
        )))
        assert clearance >= radius_px + 1.0, (
            f"{column}: a symbol touches the frame."
        )

    for kw_text, ax in zip(kw_texts, regional_axes):
        if kw_text is None:
            continue
        box = kw_text.get_window_extent(renderer)
        assert (
            box.x0 >= ax.bbox.x0 and box.x1 <= ax.bbox.x1
            and box.y1 <= ax.bbox.y1
        ), "A KW label extends outside its panel."

    for annotation in rho_annotations:
        bounds = annotation.get_window_extent(renderer)
        assert (
            bounds.x0 >= forest_ax.bbox.x0
            and bounds.x1 <= forest_ax.bbox.x1
            and bounds.y0 >= forest_ax.bbox.y0
            and bounds.y1 <= forest_ax.bbox.y1
        ), f"Forest annotation extends outside the frame: {annotation.get_text()}"

    title_a = panel_labels[0][2].get_window_extent(renderer)
    legend_a = forest_legend.get_window_extent(renderer)
    assert title_a.x1 + 6 < legend_a.x0, (
        "Panel a title overlaps the legend. Shorten the title or legend."
    )

    for ax, letter_artist, title_artist in panel_labels[1:]:
        t_box = title_artist.get_window_extent(renderer)
        assert t_box.x1 <= ax.bbox.x1, "A panel title is wider than its panel."

    # Panel d: title (left) and KW label (right) must not collide.
    d_ax = regional_axes[2]
    d_title = panel_labels[3][2].get_window_extent(renderer)
    d_kw = d_ax._right_title.get_window_extent(renderer)
    assert d_title.x1 + 6 < d_kw.x0, "Panel d title overlaps its KW label."

    for row_axes in (regional_axes[:3], regional_axes[3:]):
        bounds = [ax.get_tightbbox(renderer) for ax in row_axes]
        for left, right in zip(bounds, bounds[1:]):
            assert not left.overlaps(right), (
                "Regional panel decorations overlap. Increase w_pad slightly."
            )

    # Vertical gap between the b–d row and the e–f row.
    upper = min(ax.get_tightbbox(renderer).y0 for ax in regional_axes[:3])
    lower = max(
        max(
            ax.get_tightbbox(renderer).y1,
            panel_labels[i + 4][1].get_bbox_patch().get_window_extent(renderer).y1,
        )
        for i, ax in enumerate(regional_axes[3:])
    )
    gap_mm = (upper - lower) / fig.dpi * MM_PER_INCH
    assert gap_mm > 2.5, "Rows b–d and e–f are too close. Increase ROW_GAP_RATIO."
    print(f"Gap between panel rows: {gap_mm:.1f} mm")

    _lg = key_ax.get_legend().get_window_extent(renderer)
    assert _lg.x0 >= key_ax.bbox.x0 - 1 and _lg.x1 <= key_ax.bbox.x1 + 1, (
        "The key box is wider than its grid cell. Reduce KEY_FONT_SIZE."
    )
    assert _lg.y0 >= key_ax.bbox.y0 - 1 and _lg.y1 <= key_ax.bbox.y1 + 1, (
        "The key box is taller than its grid cell. Reduce KEY_FONT_SIZE."
    )

    # 9. Export PNG and LZW TIFF
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for extension, file_format, dpi in (
        ("png", "png", 300),
        ("tif", "tiff", 600),
    ):
        destination = OUTPUT_DIR / f"Figure_4.{extension}"
        options = {
            "format": file_format,
            "dpi": dpi,
            "facecolor": "white",
            "bbox_inches": "tight",
            "pad_inches": 0.05,
        }
        if file_format == "tiff":
            options["pil_kwargs"] = {"compression": "tiff_lzw"}

        with BytesIO() as buffer:
            fig.savefig(buffer, **options)
            payload = buffer.getvalue()

        with Image.open(BytesIO(payload)) as image:
            px_w, px_h = image.size
            dpi_x, dpi_y = image.info.get("dpi", (dpi, dpi))
            if file_format == "tiff":
                assert image.info.get("compression") == "tiff_lzw"

        try:
            destination.write_bytes(payload)
        except OSError as exc:
            raise OSError(
                f"Could not write:\n{destination}\n"
                "Check that the folder is writable and the output file is not open."
            ) from exc

        print(
            f"Saved: {destination} | {px_w} × {px_h} px | "
            f"{px_w / dpi_x * MM_PER_INCH:.2f} × "
            f"{px_h / dpi_y * MM_PER_INCH:.2f} mm | {dpi} dpi"
        )

    print("Plots by region:", counts.to_dict(), "| Font:", FONT)
    print(
        f"Forest: {len(forest)} associations | "
        f"{forest['CI_excludes_zero'].sum()} CIs exclude zero | "
        f"{len(rho_annotations)} BH-significant labels"
    )
    for region, value in off_scale_records:
        print(f"Panel d: {region}, {value:g} mg kg⁻¹ shown by an off-scale arrow.")

    plt.show()
