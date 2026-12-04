import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, MaxNLocator
from PIL import Image
from scipy.stats import spearmanr


# 1. Paths and figure settings
BASE_DIR = Path(__file__).resolve().parents[1]
WORKBOOK = BASE_DIR / "Data" / "Figure_2_Data.xlsx"
OUTPUT_DIR = BASE_DIR / "figure_outputs"

if not WORKBOOK.is_file():
    raise FileNotFoundError(f"Figure 2 workbook not found:\n{WORKBOOK}")


FONT_DIR = Path(r"C:\Windows\Fonts")
FIGURE_NAME = "Figure_2_180mm_single_revisit_color"

DPI = 300
WIDTH_PX, HEIGHT_PX = 2126, 1961
CH4_LINTHRESH = 1.0
SHOW_ZERO_BASELINES = True

CH4 = "CH4_umol_m2_h"
CO2 = "CO2_mmol_m2_h"
VISIT_KEYS = ["Campaign", "PlotID"]

# All revisit (C2, prime) deployments use one color in every cluster.
REVISIT_CAMPAIGN = "C2"
REVISIT_COLOR = "#4A5360"

# Record-level review flag: open in BOTH panels a and b.
FLAG_NEGATIVE_EITHER_GAS = True
EXTREME_REVIEW_IDS = {
    "Sheet2_R024",  # CH4 85,788 µmol m-2 h-1, plot 10'
    "Sheet1_R078",  # CH4 4,978.7 µmol m-2 h-1, plot 20
    # Add "Sheet2_R020" here to open the CH4 6,935 / CO2 122 record.
}

SECTORS = {
    "NW": ("#1175AF", "s"),
    "NE": ("#D55E00", "v"),
    "W":  ("#17A431", "o"),
    "E":  ("#E51889", "D"),
}

BORDER = "#313131"
BOX_EDGE = "#505050"
BOX_FACE = "#ECECEC"
MEDIAN = "#202020"
DIVIDER = "#777777"


# 2. Font setup
for font_file in FONT_DIR.glob("times*.ttf"):
    font_manager.fontManager.addfont(str(font_file))

try:
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    font = "Times New Roman"
except ValueError:
    font = "DejaVu Serif"
    warnings.warn("Times New Roman not found; using DejaVu Serif.", stacklevel=1)

plt.rcParams.update({
    "font.family": font,
    "font.size": 7.5,
    "axes.labelweight": "bold",
    "axes.linewidth": 0.55,
    "axes.edgecolor": BORDER,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.bbox": None,
    "mathtext.fontset": "custom",
    "mathtext.rm": font,
    "mathtext.it": f"{font}:italic",
    "mathtext.bf": f"{font}:bold",
})


# 3. Read workbook and validate the deployment-to-visit join
with pd.ExcelFile(WORKBOOK) as excel:
    records = pd.read_excel(
        excel, sheet_name="Data", header=3
    ).dropna(how="all")
    visits = pd.read_excel(
        excel, sheet_name="Plot_Visits", header=3
    ).dropna(how="all")

assert len(records) == 120, f"Expected 120 deployments; found {len(records)}."
assert len(visits) == 29, f"Expected 29 visits; found {len(visits)}."
assert records["Record_ID"].notna().all() and records["Record_ID"].is_unique
assert visits["Visit_ID"].notna().all() and visits["Visit_ID"].is_unique
assert records[VISIT_KEYS].notna().all().all()
assert visits[VISIT_KEYS].notna().all().all()
assert not visits.duplicated(VISIT_KEYS).any()

joined = records.merge(
    visits[VISIT_KEYS + ["Visit_ID", "Cluster"]],
    on=VISIT_KEYS,
    how="left",
    validate="many_to_one",
    indicator=True,
    suffixes=("", "_visit"),
)

assert len(joined) == len(records) and joined["Record_ID"].is_unique
assert joined["_merge"].eq("both").all(), "Some deployments did not match a visit."
assert joined["Cluster"].eq(joined["Cluster_visit"]).all(), "Cluster mismatch."
assert joined["Visit_ID"].nunique() == len(visits)
assert np.isfinite(joined[[CH4, CO2, "Plot_No"]].to_numpy(dtype=float)).all()

unknown_ids = set(EXTREME_REVIEW_IDS) - set(joined["Record_ID"])
if unknown_ids:
    raise ValueError(f"Unknown review Record_IDs: {sorted(unknown_ids)}")

joined["review"] = joined["Record_ID"].isin(EXTREME_REVIEW_IDS)
if FLAG_NEGATIVE_EITHER_GAS:
    joined["review"] |= joined[CH4].lt(0) | joined[CO2].lt(0)


# 4. Validate visit medians and calculate C1 correlation
by_visit = joined.groupby("Visit_ID")
assert by_visit["Plot_No"].nunique().eq(1).all()

medians = by_visit[[CH4, CO2]].median().rename(columns={CH4: "mx", CO2: "my"})
plot_numbers = by_visit["Plot_No"].first().rename("Plot_No")

visits = (
    visits.merge(medians, on="Visit_ID", validate="one_to_one")
    .merge(plot_numbers, on="Visit_ID", validate="one_to_one")
)

computed = visits[["mx", "my"]].to_numpy(dtype=float)
stored = visits[["CH4 median", "CO2 median"]].to_numpy(dtype=float)
median_error = np.abs(computed - stored)

bad = ~np.isclose(computed, stored, atol=1e-10, rtol=1e-10).all(axis=1)
if bad.any():
    details = visits.loc[
        bad, ["Visit_ID", "mx", "CH4 median", "my", "CO2 median"]
    ]
    raise ValueError(
        "Stored and recomputed visit medians differ:\n"
        + details.to_string(index=False)
    )

sector_order = {sector: i for i, sector in enumerate(SECTORS)}
visits["sector_order"] = visits["Cluster"].map(sector_order)
assert visits["sector_order"].notna().all(), "Unexpected sector in workbook."

visits = visits.sort_values(
    ["sector_order", "Plot_No", "Campaign"]
).reset_index(drop=True)

c1 = visits.loc[visits["Campaign"].eq("C1")].copy()
assert len(c1) == 20 and c1["PlotID"].is_unique

visible = c1.loc[c1["mx"].gt(0)].copy()
hidden = c1.loc[c1["mx"].le(0), ["PlotID", "mx"]]
assert not visible.empty, "No positive C1 CH₄ medians for the log axis."

rho = spearmanr(c1["mx"], c1["my"]).statistic
rho_visible = (
    spearmanr(visible["mx"], visible["my"]).statistic
    if len(visible) >= 2 else np.nan
)

rows_by_position = [
    by_visit.get_group(visit_id).sort_values("Record_ID")
    for visit_id in visits["Visit_ID"]
]


# 5. Figure layout and axes
fig = plt.figure(
    figsize=(WIDTH_PX / DPI, HEIGHT_PX / DPI),
    dpi=DPI,
    layout="none",
    facecolor="white",
)

left, width = 0.125, 0.75
b_bottom, ab_height = 0.412, 0.265
c_bottom, c_top = 0.108, 0.357

ax_a = fig.add_axes([left, b_bottom + ab_height, width, ab_height])
ax_b = fig.add_axes([left, b_bottom, width, ab_height], sharex=ax_a)
ax_c = fig.add_axes([left, c_bottom, width, c_top - c_bottom])
axes = (ax_a, ax_b, ax_c)

ax_b.spines["top"].set_visible(False)

for ax in axes:
    ax.set_axisbelow(True)
    ax.grid(False, axis="both", which="both")
    ax.tick_params(which="major", direction="in", length=3, width=0.55)
    ax.tick_params(which="minor", direction="in", length=1.7, width=0.45)

    for spine in ax.spines.values():
        spine.set_color(BORDER)
        spine.set_linewidth(0.55)

superscripts = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def format_ch4_tick(value, _position):
    if value == 0:
        return "0"
    sign = "−" if value < 0 else ""
    exponent = str(round(np.log10(abs(value)))).translate(superscripts)
    return f"{sign}10{exponent}"


ax_a.set_yscale("symlog", linthresh=CH4_LINTHRESH)
ax_a.yaxis.set_major_locator(FixedLocator(
    [-1000, -100, -10, -1, 0, 1, 10, 100, 1000, 10000]
))
ax_a.yaxis.set_major_formatter(FuncFormatter(format_ch4_tick))
ax_a.set_ylabel("CH₄ flux (µmol m⁻² h⁻¹)", fontweight="bold")

ax_b.yaxis.tick_right()
ax_b.yaxis.set_label_position("right")
ax_b.yaxis.set_major_locator(MaxNLocator(nbins=7))
ax_b.set_ylabel("CO₂ flux (mmol m⁻² h⁻¹)", fontweight="bold")


# 6. Panels a and b: boxplots plus all deployment points
positions = np.arange(len(visits))

for ax, column in ((ax_a, CH4), (ax_b, CO2)):
    if SHOW_ZERO_BASELINES:
        ax.axhline(0, color="#A6A6A6", linewidth=0.45, zorder=1)

    ax.boxplot(
        [rows[column].to_numpy(dtype=float) for rows in rows_by_position],
        positions=positions,
        widths=0.42,
        whis=1.5,
        patch_artist=True,
        showfliers=False,
        manage_ticks=False,
        boxprops=dict(facecolor=BOX_FACE, edgecolor=BOX_EDGE, linewidth=0.55),
        medianprops=dict(color=MEDIAN, linewidth=0.9),
        whiskerprops=dict(color=BOX_EDGE, linewidth=0.55),
        capprops=dict(color=BOX_EDGE, linewidth=0.55),
        zorder=2,
    )

    for position, rows in enumerate(rows_by_position):
        sector = visits.at[position, "Cluster"]
        sector_color, marker = SECTORS[sector]
        is_revisit = visits.at[position, "Campaign"] == REVISIT_CAMPAIGN
        color = REVISIT_COLOR if is_revisit else sector_color

        offsets = (
            np.linspace(-0.19, 0.19, len(rows))
            if len(rows) > 1 else np.array([0.0])
        )
        x_vals = position + offsets
        y_vals = rows[column].to_numpy(dtype=float)
        review = rows["review"].to_numpy(dtype=bool)

        if (~review).any():
            ax.scatter(
                x_vals[~review],
                y_vals[~review],
                marker=marker,
                s=12,
                facecolors=color,
                edgecolors="white",
                linewidths=0.24,
                zorder=3,
            )

        if review.any():
            ax.scatter(
                x_vals[review],
                y_vals[review],
                marker=marker,
                s=12,
                facecolors="none",
                edgecolors=color,
                linewidths=0.75,
                zorder=4,
            )

    ax.margins(y=0.10)

visit_labels = [
    f"{int(visit.Plot_No)}{'′' if visit.Campaign == REVISIT_CAMPAIGN else ''}"
    for visit in visits.itertuples()
]

ax_b.set_xticks(positions, visit_labels, fontsize=7)
ax_b.set_xlim(-0.55, len(visits) - 0.45)
ax_b.set_xlabel("Plot visit", labelpad=2, fontweight="bold")
ax_a.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

xmin, xmax = ax_b.get_xlim()
for sector, group in visits.groupby("Cluster", sort=False):
    first, last = group.index.min(), group.index.max()

    if first > 0:
        x_fig = left + width * ((first - 0.5 - xmin) / (xmax - xmin))
        fig.add_artist(Line2D(
            [x_fig, x_fig],
            [b_bottom, b_bottom + 2 * ab_height],
            transform=fig.transFigure,
            color=DIVIDER,
            linewidth=0.65,
            linestyle=(0, (5, 3)),
            dash_capstyle="butt",
            zorder=3,
        ))

    ax_a.text(
        (first + last) / 2, 1.025, sector,
        transform=ax_a.get_xaxis_transform(),
        ha="center",
        va="bottom",
        color=SECTORS[sector][0],
        fontweight="bold",
        clip_on=False,
    )


# 7. Panel c: C1 plot medians and vertical major gridlines
ax_c.set_xscale("log")
ax_c.xaxis.set_major_locator(LogLocator(base=10))
ax_c.grid(axis="x", which="major", color="#D9D9D9", linewidth=0.45)

for sector, group in visible.groupby("Cluster", sort=False):
    color, marker = SECTORS[sector]
    ax_c.scatter(
        group["mx"], group["my"],
        marker=marker,
        color=color,
        s=23,
        edgecolors="white",
        linewidths=0.25,
        zorder=3,
    )

ax_c.set_xlabel(
    "CH₄ plot median (µmol m⁻² h⁻¹)", labelpad=3, fontweight="bold"
)
ax_c.set_ylabel("CO₂ plot median (mmol m⁻² h⁻¹)", fontweight="bold")
ax_c.margins(x=0.08, y=0.13)

stat_text = f"Spearman ρ = {rho:.2f}  |  n = {len(c1)}"
if not hidden.empty:
    stat_text = (
        f"All pairs: ρ = {rho:.2f}, n = {len(c1)}\n"
        f"Visible pairs: ρ = {rho_visible:.2f}, n = {len(visible)}"
    )

ax_c.text(
    0.025, 0.94, stat_text,
    transform=ax_c.transAxes,
    ha="left",
    va="top",
    bbox=dict(facecolor="white", edgecolor="none", pad=1),
)


# 8. Panel letters and legends
for ax, letter in zip(axes, "abc"):
    ax.text(
        0.994, 0.982, letter,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontweight="bold",
        fontsize=9,
        bbox=dict(
            boxstyle="square,pad=0.13",
            facecolor="white",
            edgecolor=BORDER,
            linewidth=0.55,
        ),
        zorder=10,
    )

sector_handles = [
    Line2D(
        [], [], marker=marker, linestyle="none", color=color,
        markersize=4.5, label=sector,
    )
    for sector, (color, marker) in SECTORS.items()
]

review_color, review_marker = SECTORS["NW"]
box_handle = (
    Rectangle((0, 0), 1, 1, facecolor=BOX_FACE, edgecolor=BOX_EDGE, lw=0.55),
    Line2D([], [], color=MEDIAN, lw=0.9),
)

key_handles = [
    Line2D(
        [], [], marker=review_marker, linestyle="none",
        markerfacecolor="none", markeredgecolor=review_color,
        markeredgewidth=0.75, markersize=4.5,
    ),
    Line2D(
        [], [], marker=review_marker, linestyle="none",
        color=REVISIT_COLOR, markersize=4.5,
    ),
    box_handle,
]
key_labels = [
    "Open symbols: raw-trace review (a, b)",
    "Revisit (′): dark slate (a, b)",
    "Visit boxplot (a, b)",
]

legend_options = dict(
    loc="lower center",
    frameon=False,
    fontsize=7,
    handlelength=1.5,
    handletextpad=0.45,
    columnspacing=1.3,
    borderaxespad=0,
    borderpad=0.20,
)

key_legend = fig.legend(
    key_handles,
    key_labels,
    bbox_to_anchor=(0.5, 0.0),
    ncol=3,
    handler_map={tuple: HandlerTuple(ndivide=1, pad=0)},
    **legend_options,
)

sector_legend = fig.legend(
    handles=sector_handles,
    bbox_to_anchor=(0.5, 0.0),
    ncol=4,
    **legend_options,
)


# 9. Position legends using rendered heights
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
fig_height = fig.bbox.height


def points_to_pixels(points):
    return points * fig.dpi / 72.0


def place_legend_bottom(legend, target_y_px):
    box = legend.get_window_extent(renderer)
    anchor = legend.get_bbox_to_anchor()
    shift_px = target_y_px - box.y0
    legend.set_bbox_to_anchor(
        (0.5, (anchor.y0 + shift_px) / fig_height),
        transform=fig.transFigure,
    )


place_legend_bottom(key_legend, points_to_pixels(4))
key_top = key_legend.get_window_extent(renderer).y1
place_legend_bottom(sector_legend, key_top + points_to_pixels(3))
sector_top = sector_legend.get_window_extent(renderer).y1

for _ in range(3):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    c_xlabel_box = ax_c.xaxis.label.get_window_extent(renderer)
    deficit_px = sector_top + points_to_pixels(4) - c_xlabel_box.y0

    if deficit_px <= 0.25:
        break

    c_bottom += (deficit_px + 1.0) / fig_height
    if c_top - c_bottom < 0.17:
        raise RuntimeError("Not enough space for legends; increase HEIGHT_PX.")

    ax_c.set_position([left, c_bottom, width, c_top - c_bottom])


# 10. Validate layout and displayed data limits
fig.canvas.draw()
renderer = fig.canvas.get_renderer()

sector_box = sector_legend.get_window_extent(renderer)
key_box = key_legend.get_window_extent(renderer)
c_xlabel_box = ax_c.xaxis.label.get_window_extent(renderer)
b_xlabel_box = ax_b.xaxis.label.get_window_extent(renderer)

for box in (
    *(ax.get_tightbbox(renderer) for ax in axes),
    sector_box,
    key_box,
):
    assert (
        box.x0 >= 0 and box.y0 >= 0
        and box.x1 <= fig.bbox.width and box.y1 <= fig.bbox.height
    ), f"An axis or legend is outside the figure: {box}"

assert key_box.y1 < sector_box.y0, "Legend rows overlap."
assert sector_box.y1 < c_xlabel_box.y0, "Legend overlaps panel c x label."
assert b_xlabel_box.y0 > ax_c.bbox.y1 + 3, "Panel b label overlaps panel c."
assert np.isclose(ax_a.bbox.y0, ax_b.bbox.y1), "Panels a and b do not touch."

tick_boxes = [tick.get_window_extent(renderer) for tick in ax_b.get_xticklabels()]
assert not any(
    box_a.overlaps(box_b)
    for box_a, box_b in zip(tick_boxes, tick_boxes[1:])
), "Plot-visit labels overlap."

for ax, column in ((ax_a, CH4), (ax_b, CO2)):
    lower, upper = ax.get_ylim()
    assert lower < joined[column].min() and upper > joined[column].max(), (
        f"{column}: at least one deployment is outside the display limits."
    )


# 11. Export TIFF and PNG, then verify metadata
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for extension in ("tif", "png"):
    output_path = OUTPUT_DIR / f"{FIGURE_NAME}.{extension}"
    options = (
        {"pil_kwargs": {"compression": "tiff_lzw"}}
        if extension == "tif" else {}
    )

    fig.savefig(output_path, dpi=DPI, facecolor="white", **options)

    with Image.open(output_path) as saved:
        saved_dpi = saved.info.get("dpi")
        assert saved.size == (WIDTH_PX, HEIGHT_PX), saved.size
        assert saved_dpi and np.allclose(
            saved_dpi, (DPI, DPI), rtol=0, atol=0.01
        ), saved_dpi

        print(
            f"{output_path.resolve()} | {saved.size} px | "
            f"DPI: {saved_dpi} | Compression: {saved.info.get('compression', '—')}"
        )

print(f"\nDeployments: {len(joined)} | Visits: {len(visits)}")
print(f"Maximum median differences (CH₄, CO₂): {median_error.max(axis=0)}")
print(f"Spearman ρ: {rho:.4f} | C1 pairs: {len(c1)} | Visible: {len(visible)}")
print(f"Unplottable C1 pairs: {hidden.to_dict('records')}")
print(f"CH₄ symlog linear threshold: {CH4_LINTHRESH:g} µmol m⁻² h⁻¹")
print(f"Font: {font}")
print(f"Revisit color: {REVISIT_COLOR}")

review_rows = joined.loc[
    joined["review"],
    ["Record_ID", "Visit_ID", "Cluster", CH4, CO2],
].sort_values(["Cluster", "Visit_ID", "Record_ID"])
print(f"\nOpen review records (both panels): {len(review_rows)}")
print(review_rows.to_string(index=False))

plt.show()
