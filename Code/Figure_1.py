from pathlib import Path
import warnings

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter, MaxNLocator


# Input, output, and editable design settings
BASE_DIR = Path(__file__).resolve().parents[1]
WORKBOOK = BASE_DIR / "Data" / "Figure_1_Data.xlsx"
OUTPUT_DIR = BASE_DIR / "figure_outputs"
OUTPUT_STEM = "Figure_1_Journal_Style"
FIGSIZE = (11.5, 7.0)
TIFF_DPI = 300

CLUSTER_COLORS = {
    "NW": "#1175AF",
    "NE": "#D55E00",
    "W": "#17A431",
    "E": "#E51889",
}
INK = "black"
AXIS_COLOR = "#505963"
C2_COLOR = "#303842"
REPEAT_COLOR = "#67829E"
REPEAT_STYLE = (0, (4, 2.3))
SIZE_PER_DEPLOYMENT = 13

# Optional offsets in points: positive x = right; positive y = up.
# These move labels, never the data points.
OVERVIEW_LABEL_OFFSETS = {}
NW_LABEL_OFFSETS = {}

# Register Windows font files explicitly if available.
windows_fonts = Path(r"C:\Windows\Fonts")
for filename in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"):
    font_file = windows_fonts / filename
    if font_file.is_file():
        font_manager.fontManager.addfont(str(font_file))

try:
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    figure_font = "Times New Roman"
except ValueError:
    figure_font = "DejaVu Serif"
    warnings.warn(
        "Times New Roman is not available to this notebook. "
        "Using DejaVu Serif. Install Times New Roman and rerun "
        "to use the requested font.",
        stacklevel=1,
    )

STYLE = {
    "font.family": figure_font,
    "font.size": 11,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.labelsize": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.edgecolor": AXIS_COLOR,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
}


# Load the two Figure 1 sheets; Excel row 4 contains the headers.
if not WORKBOOK.is_file():
    raise FileNotFoundError(f"Figure 1 workbook not found:\n{WORKBOOK}")

with pd.ExcelFile(WORKBOOK, engine="openpyxl") as excel:
    inventory = excel.parse("Plot_Inventory", header=3).dropna(how="all")
    visits = excel.parse("Plot_Visits", header=3).dropna(how="all")

LON = "Longitude (median)"
LAT = "Latitude (median)"

for frame in (inventory, visits):
    frame["Plot_No"] = (
        frame["PlotID"].astype(str)
        .str.extract(r"(\d+)", expand=False)
        .astype(int)
    )
    frame["Label"] = frame["Plot_No"].map("P{:02d}".format)
    frame["Cluster"] = frame["Cluster"].astype(str).str.strip().str.upper()

inventory[LON] = pd.to_numeric(inventory[LON], errors="raise")
inventory[LAT] = pd.to_numeric(inventory[LAT], errors="raise")
inventory["Is_Revisited"] = (
    inventory["Revisited"].astype(str).str.strip().str.casefold().eq("yes")
)

visits["Campaign"] = visits["Campaign"].astype(str).str.strip().str.upper()
visits = visits.loc[visits["Campaign"].isin(["C1", "C2"])].copy()
visits["Date"] = pd.to_datetime(visits["Date"], errors="raise")
visits["n"] = pd.to_numeric(visits["n"], errors="raise")
visits = visits.sort_values(["Plot_No", "Date"])

nw = inventory.loc[inventory["Cluster"].eq("NW")].copy()
if nw.empty:
    raise ValueError("No NW plots found in Plot_Inventory.")


def style_map(ax, decimals):
    ax.set(xlabel="Longitude (°E)", ylabel="Latitude (°N)")

    ax.xaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontweight("bold")

    ax.xaxis.label.set_color("black")
    ax.yaxis.label.set_color("black")

    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.set_major_formatter(FormatStrFormatter(f"%.{decimals}f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter(f"%.{decimals}f"))
    ax.grid(False, which="both")
    ax.tick_params(which="major", direction="out", length=3.5, width=0.75)


def draw_map_points(ax, frame, size):
    for (cluster, revisited), group in frame.groupby(
        ["Cluster", "Is_Revisited"]
    ):
        color = CLUSTER_COLORS[cluster]
        ax.scatter(
            group[LON], group[LAT],
            s=size,
            facecolors=color if revisited else "white",
            edgecolors=color,
            linewidths=1.25,
            zorder=4,
        )


def place_labels(ax, label_rows, all_points, overrides, blocked=()):
    """Choose label offsets without shifting any plotted coordinates."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    bounds = ax.get_window_extent(renderer)
    point_pixels = ax.transData.transform(all_points[[LON, LAT]].to_numpy())
    point_pad = 5 * fig.dpi / 72
    occupied = list(blocked)

    candidates = [
        (8, 6), (8, -6), (-8, 6), (-8, -6),
        (10, 0), (-10, 0), (0, 10), (0, -10),
        (14, 10), (14, -10), (-14, 10), (-14, -10),
        (20, 8), (20, -8), (-20, 8), (-20, -8),
        (0, 18), (0, -18),
        (28, 14), (28, -14), (-28, 14), (-28, -14),
        (0, 27), (0, -27),
    ]

    for _, row in label_rows.sort_values("Plot_No").iterrows():
        xy = (row[LON], row[LAT])
        label = row["Label"]
        options = [overrides[label]] if label in overrides else candidates

        best = None
        for dx, dy in options:
            ha = "left" if dx > 0 else "right" if dx < 0 else "center"
            va = "bottom" if dy > 0 else "top" if dy < 0 else "center"
            trial = ax.annotate(
                label, xy, xytext=(dx, dy), textcoords="offset points",
                ha=ha, va=va, fontsize=9,
            )
            box = trial.get_window_extent(renderer).expanded(1.12, 1.18)
            trial.remove()

            outside = not (
                bounds.x0 + 2 <= box.x0 and box.x1 <= bounds.x1 - 2
                and bounds.y0 + 2 <= box.y0 and box.y1 <= bounds.y1 - 2
            )
            hits = np.count_nonzero(
                (point_pixels[:, 0] >= box.x0 - point_pad)
                & (point_pixels[:, 0] <= box.x1 + point_pad)
                & (point_pixels[:, 1] >= box.y0 - point_pad)
                & (point_pixels[:, 1] <= box.y1 + point_pad)
            )
            overlaps = sum(box.overlaps(other) for other in occupied)
            score = 100 * outside + 12 * hits + 20 * overlaps

            if best is None or score < best[0]:
                best = (score, dx, dy, ha, va, box)
            if score == 0:
                break

        _, dx, dy, ha, va, box = best
        leader = abs(dx) >= 14 or abs(dy) >= 12
        ax.annotate(
            label, xy, xytext=(dx, dy), textcoords="offset points",
            ha=ha, va=va, fontsize=9, color=INK, zorder=6,
            arrowprops=(
                dict(arrowstyle="-", color="#788491", lw=0.6, shrinkB=4)
                if leader else None
            ),
        )
        occupied.append(box)


def marker_handle(marker, face, edge, label, size=6.5):
    return Line2D(
        [], [],
        linestyle="none",
        marker=marker,
        markersize=size,
        markerfacecolor=face,
        markeredgecolor=edge,
        markeredgewidth=1.1,
        label=label,
    )


def add_legend(ax, handles, columns):
    ax.axis("off")
    return ax.legend(
        handles=handles,
        loc="center",
        ncol=columns,
        frameon=False,
        fontsize=10.5,
        handlelength=1.7,
        handletextpad=0.5,
        columnspacing=1.25,
        borderaxespad=0,
    )


with plt.rc_context(STYLE):
    fig = plt.figure(figsize=FIGSIZE)

    gs = fig.add_gridspec(
        3, 2,
        width_ratios=(1.0, 1.58),
        height_ratios=(1.0, 0.93, 0.35),
        left=0.085, right=0.975, bottom=0.07, top=0.94,
        wspace=0.31, hspace=0.35,
    )
    ax_map = fig.add_subplot(gs[0, 0])
    ax_nw = fig.add_subplot(gs[1, 0])
    ax_time = fig.add_subplot(gs[:2, 1])

    legend_grid = gs[2, :].subgridspec(2, 1, hspace=0.12)
    ax_legend_top = fig.add_subplot(legend_grid[0])
    ax_legend_bottom = fig.add_subplot(legend_grid[1])

    # (a) Overview and NW detail
    style_map(ax_map, decimals=2)
    draw_map_points(ax_map, inventory, size=42)
    ax_map.margins(x=0.10, y=0.19)
    ax_map.set_title("(a) Plot locations", loc="left", pad=9)

    x_pad = max((nw[LON].max() - nw[LON].min()) * 0.28, 0.0003)
    y_pad = max((nw[LAT].max() - nw[LAT].min()) * 0.23, 0.0003)
    x0, x1 = nw[LON].min() - x_pad, nw[LON].max() + x_pad
    y0, y1 = nw[LAT].min() - y_pad, nw[LAT].max() + y_pad

    ax_map.add_patch(
        Rectangle(
            (x0, y0), x1 - x0, y1 - y0,
            fill=False, linewidth=1.0, linestyle=(0, (3, 2)),
            edgecolor=CLUSTER_COLORS["NW"], zorder=5,
        )
    )

    # Callout arrow points to the edge of the box, not over the markers.
    nw_callout = ax_map.annotate(
        "NW detail below",
        xy=(x1, y1),
        xytext=(23, 10),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=10,
        fontweight="bold",
        color=CLUSTER_COLORS["NW"],
        bbox=dict(facecolor="white", edgecolor="none", pad=1.4),
        arrowprops=dict(
            arrowstyle="-|>",
            color=CLUSTER_COLORS["NW"],
            linewidth=1.1,
            mutation_scale=12,
            shrinkA=3,
            shrinkB=2,
            connectionstyle="arc3,rad=0.14",
        ),
        zorder=8,
    )

    style_map(ax_nw, decimals=3)
    draw_map_points(ax_nw, nw, size=40)
    ax_nw.set(xlim=(x0, x1), ylim=(y0, y1))

    # A second, short arrow introduces the zoom without crossing any data.
    ax_nw.annotate(
        "",
        xy=(0.025, 1.03), xytext=(0.025, 1.16),
        xycoords="axes fraction", textcoords="axes fraction",
        annotation_clip=False,
        arrowprops=dict(
            arrowstyle="-|>", color=CLUSTER_COLORS["NW"],
            linewidth=1.1, mutation_scale=12, shrinkA=0, shrinkB=0,
        ),
    )
    ax_nw.text(
        0.055, 1.065, "NW detail",
        transform=ax_nw.transAxes,
        ha="left", va="bottom",
        fontsize=12, fontweight="bold", color=CLUSTER_COLORS["NW"],
    )

    # (b) Timeline: line lengths follow the actual sampling dates.
    for plot_no, group in visits.groupby("Plot_No"):
        c1_dates = group.loc[group["Campaign"].eq("C1"), "Date"]
        c2_dates = group.loc[group["Campaign"].eq("C2"), "Date"]
        if not c1_dates.empty and not c2_dates.empty:
            ax_time.plot(
                [c1_dates.min(), c2_dates.max()], [plot_no, plot_no],
                color=REPEAT_COLOR, linestyle=REPEAT_STYLE,
                linewidth=1.25, zorder=2,
            )

    first = visits.loc[visits["Campaign"].eq("C1")]
    for cluster, group in first.groupby("Cluster"):
        ax_time.scatter(
            group["Date"], group["Plot_No"],
            s=SIZE_PER_DEPLOYMENT * group["n"],
            marker="o", color=CLUSTER_COLORS[cluster],
            edgecolors="white", linewidths=0.55, zorder=3,
        )

    repeat = visits.loc[visits["Campaign"].eq("C2")]
    ax_time.scatter(
        repeat["Date"], repeat["Plot_No"],
        s=SIZE_PER_DEPLOYMENT * repeat["n"],
        marker="s", color=C2_COLOR,
        edgecolors="white", linewidths=0.55, zorder=4,
    )

    plot_numbers = sorted(inventory["Plot_No"].unique())
    ax_time.set(
        xlabel="Sampling date",
        ylabel="Plot ID",
        xlim=(
            visits["Date"].min() - pd.Timedelta(days=20),
            visits["Date"].max() + pd.Timedelta(days=20),
        ),
        ylim=(max(plot_numbers) + 0.65, min(plot_numbers) - 0.65),
    )
    ax_time.xaxis.label.set_fontweight("bold")
    ax_time.yaxis.label.set_fontweight("bold")

    ax_time.xaxis.label.set_color("black")
    ax_time.yaxis.label.set_color("black")
    ax_time.set_yticks(plot_numbers)
    ax_time.set_yticklabels([f"P{number:02d}" for number in plot_numbers])
    ax_time.set_title("(b) Sampling timeline", loc="left", pad=9)
    ax_time.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax_time.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax_time.grid(False, which="both")
    ax_time.minorticks_off()
    ax_time.tick_params(
        axis="y", which="major", direction="out",
        left=True, right=False, length=5, width=0.85, pad=6,
    )
    ax_time.tick_params(
        axis="x", which="major", direction="out",
        bottom=True, top=False, length=4, width=0.8, pad=5,
    )

    # Legend row 1: cluster colours and map marker fill.
    top_handles = [
        Line2D([], [], color="none", label="Cluster:"),
        *[
            marker_handle("o", colour, colour, cluster)
            for cluster, colour in CLUSTER_COLORS.items()
        ],
        marker_handle("o", INK, INK, "Map: revisited"),
        marker_handle("o", "white", INK, "Map: C1 only"),
    ]
    legend_top = add_legend(ax_legend_top, top_handles, len(top_handles))
    legend_top.get_texts()[0].set_fontweight("bold")

    # Legend row 2: campaign, repeat connector, and observed marker sizes.
    counts = sorted(visits["n"].astype(int).unique())
    example_counts = sorted({counts[0], counts[len(counts) // 2], counts[-1]})
    bottom_handles = [
        marker_handle("o", "#69737E", "#69737E", "C1 visit"),
        marker_handle("s", C2_COLOR, C2_COLOR, "C2 visit"),
        Line2D(
            [], [], color=REPEAT_COLOR, linestyle=REPEAT_STYLE,
            linewidth=1.25, label="Same plot, C1–C2",
        ),
        Line2D([], [], color="none", label="Deployments per visit:"),
        *[
            marker_handle(
                "o", "#69737E", "#69737E", str(count),
                size=np.sqrt(SIZE_PER_DEPLOYMENT * count),
            )
            for count in example_counts
        ],
    ]
    legend_bottom = add_legend(
        ax_legend_bottom, bottom_handles, len(bottom_handles)
    )
    legend_bottom.get_texts()[3].set_fontweight("bold")

    # Resolve label positions after the layout has been drawn.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    place_labels(
        ax_map,
        inventory.loc[inventory["Cluster"].ne("NW")],
        inventory,
        OVERVIEW_LABEL_OFFSETS,
        blocked=[nw_callout.get_window_extent(renderer)],
    )
    place_labels(ax_nw, nw, nw, NW_LABEL_OFFSETS)

    # Save the figure in multiple formats.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUTPUT_DIR / f"{OUTPUT_STEM}.pdf"
    tif_path = OUTPUT_DIR / f"{OUTPUT_STEM}.tif"

    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(
        tif_path,
        format="tiff",
        dpi=TIFF_DPI,
        bbox_inches="tight",
        pad_inches=0.08,
        facecolor="white",
    )
    plt.show()

print(f"Font used: {figure_font}")
print(f"PDF saved: {pdf_path}")
print(f"TIFF saved: {tif_path} ({TIFF_DPI} dpi)")

