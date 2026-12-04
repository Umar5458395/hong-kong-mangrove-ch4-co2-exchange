from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import NullLocator
from matplotlib.transforms import Affine2D, ScaledTranslation
from scipy.stats import wilcoxon


# ============================================================
# 1. Input, output and appearance
# ============================================================
BASE_DIR = Path(__file__).resolve().parents[1]
FILENAME = "Mangrove_Analysis_Models_v2.xlsx"
WORKBOOK = BASE_DIR / "Data" / FILENAME

if not WORKBOOK.is_file():
    raise FileNotFoundError(f"Figure 5 workbook not found:\n{WORKBOOK}")

OUT = BASE_DIR / "figure_outputs"
OUT.mkdir(parents=True, exist_ok=True)
PNG = OUT / "Figure_5_paired_fluxes_final.png"
TIF = OUT / "Figure_5_paired_fluxes_final.tif"

# Main visual settings (points)
BOX_PT = 10.0          # small reference-style panel box
LETTER_PT = 8.3
TITLE_PT = 10.0
STATS_PT = 8.6
LEGEND_PT = 9.5

# Nature-inspired muted diverging palette (colorblind-safe & print-ready)
BLACK = "#111111"
UP = "#1B7878"         # Deep Coastal Teal (Increase: Repeat > First)
DOWN = "#C85A32"       # Warm Terracotta / Rust (Decrease: Repeat < First)
ZERO = "#7A7A7A"

MARKER = {"NW": "s", "NE": "v", "E": "D", "W": "o"}
SIZE = {"NW": 30, "NE": 38, "E": 32, "W": 32}
EXPECTED_IDS = {"P3", "P5", "P6", "P7", "P10", "P11", "P13", "P14", "P16"}

GASES = [
    ("CH4", "CH₄", "µmol m⁻² h⁻¹"),
    ("CO2", "CO₂", "mmol m⁻² h⁻¹"),
]


# ============================================================
# 2. Read paired plot names, inventory clusters and raw fluxes
# ============================================================
def plot_ids(series):
    number = series.astype("string").str.extract(
        r"(?i)^\s*(?:plot|p)\s*0*(\d+)\s*$", expand=False
    )
    return "P" + number


raw_cols = {
    "CH4": "CH4_raw_nmol_m2_s",
    "CO2": "CO2_raw_umol_m2_s",
}

with pd.ExcelFile(WORKBOOK, engine="openpyxl") as book:
    paired = pd.read_excel(
        book, sheet_name="Paired_Plots", header=3, usecols=["PlotID"]
    )
    inventory = pd.read_excel(
        book, sheet_name="Plot_Inventory", header=3,
        usecols=["PlotID", "Cluster"],
    )
    data = pd.read_excel(
        book, sheet_name="Data", header=3,
        usecols=["Record_ID", "Campaign", "PlotID", *raw_cols.values()],
    )

ids = plot_ids(paired["PlotID"]).dropna().tolist()
if len(ids) != 9 or set(ids) != EXPECTED_IDS:
    raise ValueError(f"Paired_Plots: expected nine revisited plots; found {ids}")

inventory["ID"] = plot_ids(inventory["PlotID"])
inventory["Cluster"] = (
    inventory["Cluster"].astype("string").str.strip().str.upper()
)
inv = inventory.loc[inventory["ID"].isin(ids), ["ID", "Cluster"]]
if inv["ID"].duplicated().any():
    raise ValueError("Plot_Inventory mein duplicate paired plot ID hai.")

clusters = inv.set_index("ID")["Cluster"].reindex(ids)
invalid = ~clusters.isin(MARKER)
if invalid.any():
    raise ValueError(
        "Cluster missing ya invalid hai: "
        + ", ".join(clusters.index[invalid])
    )

data["ID"] = plot_ids(data["PlotID"])
data["Campaign"] = data["Campaign"].astype("string").str.strip().str.upper()
d = data.loc[
    data["ID"].isin(ids) & data["Campaign"].isin(["C1", "C2"])
].copy()

if d["Record_ID"].isna().any() or d["Record_ID"].duplicated().any():
    raise ValueError("Paired deployments mein missing ya duplicate Record_ID hai.")

# Apply workbook conversion once, to the RAW columns only.
for gas, col in raw_cols.items():
    values = pd.to_numeric(d[col], errors="coerce").to_numpy(dtype=float)
    bad = ~np.isfinite(values)
    if bad.any():
        records = ", ".join(d.loc[bad, "Record_ID"].astype(str))
        raise ValueError(f"{col}: invalid flux for {records}")
    d[gas] = values * 3.6

visits = d.groupby(["ID", "Campaign"])[["CH4", "CO2"]].median()
needed = pd.MultiIndex.from_product([ids, ["C1", "C2"]], names=["ID", "Campaign"])
missing = needed.difference(visits.index)
if len(missing):
    raise ValueError(f"Data sheet mein visits missing hain: {missing.tolist()}")

q = pd.DataFrame(index=pd.Index(ids, name="ID"))
q["Cluster"] = clusters
for gas, _, _ in GASES:
    wide = visits[gas].unstack("Campaign").reindex(ids)
    q[f"{gas}_first"] = wide["C1"]
    q[f"{gas}_repeat"] = wide["C2"]
    q[f"{gas}_delta"] = wide["C2"] - wide["C1"]

present = [cl for cl in MARKER if cl in set(q["Cluster"])]


# ============================================================
# 3. Font, signed labels and panel headers
# ============================================================
try:
    font_manager.findfont("Times New Roman", fallback_to_default=False)
except ValueError as exc:
    raise RuntimeError(
        "Times New Roman install karein aur Jupyter kernel restart karein."
    ) from exc

STYLE = {
    "font.family": "Times New Roman",
    "font.size": 8.5,
    "text.color": BLACK,
    "axes.titlecolor": BLACK,
    "axes.labelcolor": BLACK,
    "axes.edgecolor": BLACK,
    "xtick.color": BLACK,
    "ytick.color": BLACK,
    "legend.labelcolor": BLACK,
    "axes.labelsize": 9.3,
    "axes.labelweight": "bold",
    "axes.labelpad": 2,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.spines.left": True,
    "axes.spines.right": True,
    "axes.spines.top": True,
    "axes.spines.bottom": True,
    "axes.linewidth": 0.8,
    "axes.unicode_minus": True,
    "axes.grid": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}


def signed(value):
    if value == 0:
        return "0.00"
    return ("+" if value > 0 else "−") + f"{abs(value):,.2f}"


def change_colour(value):
    return UP if value > 0 else DOWN if value < 0 else ZERO


def panel_header(ax, letter, title, note):
    """
    Title on the upper line.
    Small boxed letter at the top-left frame corner.
    Sample size / statistics right-aligned on the same baseline as the box.
    """
    fig = ax.figure

    point_transform = (
        Affine2D().scale(1 / 72)
        + fig.dpi_scale_trans
        + ScaledTranslation(0, 1, ax.transAxes)
    )

    ax.add_patch(
        Rectangle(
            (0, 0), BOX_PT, BOX_PT,
            transform=point_transform,
            facecolor="white", edgecolor=BLACK, linewidth=0.75,
            clip_on=False, zorder=10,
        )
    )
    ax.text(
        BOX_PT / 2, BOX_PT / 2, letter,
        transform=point_transform,
        ha="center", va="center",
        fontsize=LETTER_PT, fontweight="bold",
        color=BLACK, clip_on=False, zorder=11,
    )

    ax.annotate(
        title, xy=(0, 1), xycoords="axes fraction",
        xytext=(0, BOX_PT + 1.5), textcoords="offset points",
        ha="left", va="bottom",
        fontsize=TITLE_PT, fontweight="bold", color=BLACK,
        annotation_clip=False,
    )

    ax.annotate(
        note, xy=(1, 1), xycoords="axes fraction",
        xytext=(-1, BOX_PT / 2), textcoords="offset points",
        ha="right", va="center",
        fontsize=STATS_PT, color=BLACK,
        annotation_clip=False,
    )


def label_endpoints(ax, values, names):
    """Separate repeat-visit labels without changing measured positions."""
    values = np.asarray(values, dtype=float)
    xy = np.column_stack((np.ones(len(values)), values))
    original = ax.transData.transform(xy)[:, 1]
    order = np.argsort(original, kind="stable")
    y = original[order].copy()

    px = ax.figure.dpi / 72
    bottom = ax.bbox.ymin + 5 * px
    top = ax.bbox.ymax - 5 * px
    gap = min(8.5 * px, (top - bottom) / max(1, len(y) - 1))

    y[0] = max(y[0], bottom)
    for j in range(1, len(y)):
        y[j] = max(y[j], y[j - 1] + gap)

    y[-1] = min(y[-1], top)
    for j in range(len(y) - 2, -1, -1):
        y[j] = min(y[j], y[j + 1] - gap)

    for j, idx in enumerate(order):
        text_y = ax.transData.inverted().transform((ax.bbox.xmin, y[j]))[1]
        moved = abs(y[j] - original[idx]) > px
        ax.annotate(
            names[idx], xy=(1, values[idx]), xytext=(1.10, text_y),
            ha="left", va="center", fontsize=8, color=BLACK, zorder=6,
            arrowprops=(
                dict(arrowstyle="-", color="0.45", lw=0.55,
                     shrinkA=1, shrinkB=3)
                if moved else None
            ),
        )


# ============================================================
# 4. Compact figure and larger single-row legend
# ============================================================
with plt.rc_context(STYLE):
    fig, axes = plt.subplots(
        2, 2, figsize=(7.65, 5.45), dpi=150,
        gridspec_kw={"width_ratios": [1, 1.20]},
    )
    fig.subplots_adjust(
        left=0.087, right=0.987, bottom=0.087, top=0.885,
        wspace=0.19, hspace=0.42,
    )

    handles = [Patch(facecolor="none", edgecolor="none", label="Cluster")]
    handles.extend(
        Line2D(
            [], [], linestyle="none", marker=MARKER[cl],
            markerfacecolor="#3B4248", markeredgecolor="#3B4248",
            markersize=np.sqrt(SIZE[cl]), label=cl,
        )
        for cl in present
    )
    handles.extend([
        Patch(facecolor=UP, edgecolor="none", label="Increase (Repeat > First)"),
        Patch(facecolor=DOWN, edgecolor="none", label="Decrease (Repeat < First)"),
    ])

    legend = fig.legend(
        handles=handles, loc="upper center",
        bbox_to_anchor=(0.52, 0.994), ncol=len(handles),
        frameon=False, fontsize=LEGEND_PT,
        handlelength=0.95, handletextpad=0.35, columnspacing=1.0,
        borderpad=0, borderaxespad=0,
    )
    for text in legend.get_texts():
        text.set_color(BLACK)
        if text.get_text() == "Cluster" or text.get_text().startswith(
            ("Increase", "Decrease")
        ):
            text.set_fontweight("bold")

    names = q.index.to_numpy()
    cl_values = q["Cluster"].to_numpy()
    powers = [-100, -10, 0, 10, 100, 1000]
    power_labels = ["−10²", "−10¹", "0", "10¹", "10²", "10³"]

    endpoints = []
    summaries = []

    for row, (gas, symbol, unit) in enumerate(GASES):
        slope, bar = axes[row]
        first = q[f"{gas}_first"].to_numpy(dtype=float)
        repeat = q[f"{gas}_repeat"].to_numpy(dtype=float)
        delta = q[f"{gas}_delta"].to_numpy(dtype=float)
        colours = [change_colour(v) for v in delta]

        test = wilcoxon(delta, alternative="two-sided", method="exact")
        median = np.median(delta)
        stats = (
            f"W = {test.statistic:.0f}, p = {test.pvalue:.3f}, "
            f"Median Δ = {signed(median)}"
        )
        summaries.append((symbol, test.statistic, test.pvalue, median, unit))

        # ---- Panels a and c: plot-visit medians ----
        if gas == "CH4":
            slope.set_yscale("symlog", base=10, linthresh=1)
            slope.set_ylim(-130, 6000)
            slope.set_yticks(powers, power_labels)
            slope.yaxis.set_minor_locator(NullLocator())
        else:
            slope.set_ylim(-2, 46)
            slope.set_yticks([0, 10, 20, 30, 40])

        slope.axhline(0, color="0.65", lw=0.65, ls=":", zorder=0)

        for y0, y1, c in zip(first, repeat, colours):
            slope.plot(
                [0, 1], [y0, y1], color=c, lw=1.6, alpha=0.88,
                solid_capstyle="round", zorder=2,
            )

        for x, vals in [(0, first), (1, repeat)]:
            for cl, val, c in zip(cl_values, vals, colours):
                slope.scatter(
                    x, val, marker=MARKER[cl], s=SIZE[cl],
                    color=c, edgecolors="white", linewidths=0.75, zorder=4,
                )

        slope.set_xlim(-0.15, 1.33)
        slope.set_xticks([0, 1], ["First visit", "Repeat visit"])
        slope.set_ylabel(f"{symbol} ({unit})")
        for tick in slope.get_xticklabels():
            tick.set_fontweight("bold")

        panel_header(
            slope, ("a", "c")[row], f"{symbol} plot medians",
            f"n = {len(q)} paired plots",
        )
        endpoints.append((slope, repeat))

        # ---- Panels b and d: signed differences ----
        order = np.argsort(-delta, kind="stable")
        ds = delta[order]
        yy = np.arange(len(ds))

        if gas == "CH4":
            bar.set_xscale("symlog", base=10, linthresh=10, linscale=0.9)
            bar.set_xlim(-750, 75000)
            bar.set_xticks(powers, power_labels)
            bar.xaxis.set_minor_locator(NullLocator())
        else:
            bar.set_xlim(-22, 16.5)
            bar.set_xticks([-20, -15, -10, -5, 0, 5, 10, 15])

        bar.barh(
            yy, ds, height=0.55,
            color=[change_colour(v) for v in ds],
            edgecolor="none", alpha=0.92, zorder=2,
        )
        bar.axvline(0, color=BLACK, lw=0.85, ls=(0, (4, 3)), zorder=3)
        bar.set_yticks(yy, names[order])
        bar.set_ylim(len(ds) - 0.45, -0.55)
        bar.set_xlabel(f"Repeat − first ({unit})")

        for tick in bar.get_yticklabels():
            tick.set_fontweight("bold")

        for y, value in zip(yy, ds):
            positive = value >= 0
            bar.annotate(
                signed(value), xy=(value, y),
                xytext=(4.5 if positive else -4.5, 0), textcoords="offset points",
                ha="left" if positive else "right", va="center",
                fontsize=8, color=BLACK, zorder=5,
            )

        panel_header(bar, ("b", "d")[row], f"{symbol} paired differences", stats)

    fig.canvas.draw()
    for ax, values in endpoints:
        label_endpoints(ax, values, names)

    fig.savefig(PNG, format="png", dpi=600)
    fig.savefig(
        TIF, format="tiff", dpi=600,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.show()
    plt.close(fig)


# ============================================================
# 5. Verify plotted values and output paths
# ============================================================
audit = q[["Cluster", "CH4_delta", "CO2_delta"]].copy()
audit["CH4_delta"] = audit["CH4_delta"].map(signed)
audit["CO2_delta"] = audit["CO2_delta"].map(signed)
audit.columns = ["Cluster", "CH₄ Δ", "CO₂ Δ"]

print("Plot, cluster and signed bar-label check:")
print(audit.to_string())

print("\nExact two-sided Wilcoxon signed-rank tests:")
for symbol, W, p, med, unit in summaries:
    print(f"{symbol}: W = {W:.0f}, p = {p:.6f}, median Δ = {signed(med)} {unit}")

print(f"\nPNG: {PNG}\nTIF: {TIF}")
