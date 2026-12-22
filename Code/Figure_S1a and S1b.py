import argparse
import hashlib
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, TextArea, VPacker
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator, ScalarFormatter
from scipy.stats import linregress, t


# ============================================================
# 1. PATHS, LAYOUT AND FONT SIZES
# ============================================================

BASE_DIR = Path(
    r"D:\2nd Manuscript Document\Code and Data\Individual code and data"
)
DEFAULT_INPUT_DIR = BASE_DIR / "inputs"
DEFAULT_OUTPUT_DIR = BASE_DIR / "figure_outputs"

DEFAULT_DPI = 300
SAVE_PDF = False
EXPECTED_FITS = 240

GAS_COLUMNS = {"CH4": 3, "CO2": 4}
GAS_LABEL = {"CH4": "CH₄", "CO2": "CO₂"}
CONC_UNIT = {"CH4": "ppb", "CO2": "ppm"}

EXCLUDE = {
    ("C2", 7, "ID_test_114/REP_1"),
}

# CH4 only: larger text for the 3-column figure.
# All font sizes are in points.
CH4_FONTS = {
    "legend": 12.0,
    "letter": 12.0,
    "title": 11.2,
    "metrics": 10.8,
    "flag": 10.6,
    "axis_label": 12.4,
    "tick": 10.0,
}

# CO2: original font sizes.
CO2_FONTS = {
    "legend": 10.2,
    "letter": 10.0,
    "title": 9.3,
    "metrics": 8.9,
    "flag": 8.8,
    "axis_label": 10.4,
    "tick": 8.2,
}

FONTS = {"CH4": CH4_FONTS, "CO2": CO2_FONTS}

PANEL_WSPACE = 0.25
PANEL_HSPACE = 0.48

RAW_COLOR = "#3375B5"
FIT_COLOR = "#CF5700"
STATUS_COLOR = "#BF1D28"
NEGATIVE_COLOR = "#2B9A52"
MAXIMUM_COLOR = "#92400E"
OTHER_FLAG_COLOR = "#46505B"
METRICS_COLOR = "#202124"
BORDER_COLOR = "#292929"
DEADBAND_COLOR = "#E9EDF0"
FIT_WIN_COLOR = "#F3F8F3"

ARRAY_FIELDS = {"x", "y", "mask", "pred", "err"}


def choose_font():
    available = {item.name for item in font_manager.fontManager.ttflist}
    for family in ("Times New Roman", "Liberation Serif", "DejaVu Serif"):
        if family in available:
            return family
    return "serif"


plt.rcParams.update({
    "font.family": choose_font(),
    "font.size": 9,
    "axes.linewidth": 0.75,
    "axes.edgecolor": BORDER_COLOR,
    "axes.unicode_minus": True,
    "axes.formatter.useoffset": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ============================================================
# 2. INPUT FILES
# ============================================================

def find_plot_files(folder):
    files = sorted(folder.glob("Plot*.json"))
    return files if files else sorted(folder.rglob("Plot*.json"))


def resolve_inputs_dir(cli_inputs):
    if cli_inputs is not None:
        folder = cli_inputs.expanduser()
        if folder.is_dir() and find_plot_files(folder):
            return folder
        raise FileNotFoundError(f"No Plot*.json files found in: {folder}")

    candidates = [
        DEFAULT_INPUT_DIR,
        Path.cwd() / "inputs",
        BASE_DIR,
        Path.cwd(),
    ]
    for folder in candidates:
        if folder.is_dir() and find_plot_files(folder):
            return folder

    checked = "\n".join(map(str, candidates))
    raise FileNotFoundError(f"No Plot*.json files found. Checked:\n{checked}")


def panel_letter(index):
    result = ""
    n = index + 1
    while n:
        n, rem = divmod(n - 1, 26)
        result = chr(97 + rem) + result
    return result


# ============================================================
# 3. READ RECORDS AND RECONSTRUCT OLS FITS
# ============================================================

def load_and_process_records(input_dir):
    records, omissions, hashes = [], [], []

    for fn in find_plot_files(input_dir):
        match = re.search(r"Plot([-_])(\d+)", fn.name)
        if not match:
            continue

        camp = "C1" if match.group(1) == "-" else "C2"
        plot = int(match.group(2))
        payload = fn.read_bytes()

        hashes.append({
            "File": fn.name,
            "SHA256": hashlib.sha256(payload).hexdigest(),
        })

        for ds in json.loads(payload.decode("utf-8-sig"))["datasets"]:
            for tag, block in ds.items():
                for rep, record in block.get("reps", {}).items():
                    key = f"{tag}/{rep}"
                    context = f"{fn.name}: {key}"

                    if (camp, plot, key) in EXCLUDE:
                        omissions.append([
                            camp, plot, key,
                            "Not included in manuscript dataset",
                        ])
                        continue

                    h = record.get("header", {})
                    f = record.get("footer", {})
                    d = record.get("data", {})

                    gases = [
                        g for g in f.get("fluxes", [])
                        if g.get("name") in ("ch4", "co2")
                        and g.get("F_o") is not None
                    ]
                    if not gases:
                        omissions.append([
                            camp, plot, key, "No fitted flux output"
                        ])
                        continue

                    x = np.asarray(d["timestamp"], dtype=float)
                    err = np.asarray(
                        d.get("err", np.zeros(x.size)), dtype=int
                    )

                    if x.ndim != 1 or err.shape != x.shape:
                        raise ValueError(
                            f"{context}: invalid timestamp/status arrays."
                        )

                    K = (
                        (h["TotalVolume"] / h["Area"] * 0.01)
                        * (1000.0 * f["P_o"])
                        / (8.314 * (f["T_o"] + 273.15))
                        * (1.0 - f["W_o"] / 1000.0)
                    )

                    dt = np.diff(x)
                    positive = dt[np.isfinite(dt) & (dt > 0)]

                    for g in gases:
                        gas = g["name"].upper()
                        y = np.asarray(d[g["name"]], dtype=float)

                        if y.shape != x.shape:
                            raise ValueError(
                                f"{context}, {gas}: "
                                "time/concentration lengths differ."
                            )

                        m = (
                            np.isfinite(x) & np.isfinite(y)
                            & (x > h["DeadBand"])
                        )
                        n = int(m.sum())

                        if n < 3 or np.ptp(x[m]) == 0:
                            raise ValueError(
                                f"{context}, {gas}: "
                                "insufficient data for OLS/MDF."
                            )

                        fit = linregress(x[m], y[m])
                        crit = t.ppf(0.975, n - 2)
                        mdf = K * crit * fit.stderr
                        fo = g["F_o"]
                        ols_flux = K * fit.slope

                        reasons = []
                        if fo < 0:
                            reasons.append("negative flux")
                        if g["r2"] < 0.25:
                            reasons.append("export R2 < 0.25")
                        if abs(fo) < mdf:
                            reasons.append("|Fo| < reference MDF")

                        codes = np.unique(err[err != 0])
                        if codes.size:
                            loc = (
                                " in fit window"
                                if np.any(err[m])
                                else " before fit window"
                            )
                            reasons.append(
                                "status " + ",".join(map(str, codes)) + loc
                            )

                        sign_diff = np.sign(fo) != np.sign(ols_flux)
                        threshold_diff = (
                            (abs(fo) >= mdf) != (abs(ols_flux) >= mdf)
                        )
                        if sign_diff or threshold_diff:
                            reasons.append("OLS/Fo disagreement")

                        records.append({
                            "Campaign": camp,
                            "Plot": plot,
                            "Deployment_ID": key,
                            "Date": h["Date"],
                            "Gas": gas,
                            "Fo": fo,
                            "Export_R2": g["r2"],
                            "Export_Slope": g["slope"],
                            "Export_SES": g["ses"],
                            "Export_N": g["n"],
                            "OLS_N": n,
                            "DeadBand": h["DeadBand"],
                            "Window_Start": float(x[m].min()),
                            "Window_End": float(x[m].max()),
                            "MDF_OLS": mdf,
                            "OLS_Slope": fit.slope,
                            "OLS_SE": fit.stderr,
                            "OLS_Flux": ols_flux,
                            "OLS_R2": fit.rvalue ** 2,
                            "K": K,
                            "Median_Time_Step_s": (
                                float(np.median(positive))
                                if positive.size else np.nan
                            ),
                            "Timestamp_Gaps_gt_1s": int(np.sum(dt > 1.01)),
                            "Reason": "; ".join(reasons),
                            "Decision": "Provisionally retained; review pending",
                            "Source_File": fn.name,
                            "x": x,
                            "y": y,
                            "mask": m,
                            "pred": fit.intercept + fit.slope * x,
                            "err": err,
                        })

    for camp in ("C1", "C2"):
        group = [
            r for r in records
            if r["Campaign"] == camp and r["Gas"] == "CH4"
        ]
        if group:
            peak = max(group, key=lambda r: r["Fo"])
            peak["Reason"] = "; ".join(filter(None, [
                peak["Reason"], "CH4 campaign maximum",
            ]))

    records.sort(key=lambda r: (
        r["Campaign"], r["Plot"], r["Deployment_ID"], r["Gas"]
    ))

    if len(records) != EXPECTED_FITS:
        raise ValueError(
            f"Expected {EXPECTED_FITS} gas fits, found {len(records)}. "
            "Check input files and exclusions."
        )

    for r in records:
        if r["Export_N"] != r["OLS_N"]:
            raise ValueError(
                f"Window N differs from export: {r['Source_File']}, "
                f"{r['Deployment_ID']}, {r['Gas']} "
                f"(export={r['Export_N']}, OLS={r['OLS_N']})."
            )

    flagged = [r for r in records if r["Reason"]]
    return records, flagged, omissions, hashes


# ============================================================
# 4. AUDIT TABLES
# ============================================================

def export_audit_tables(records, flagged, omissions, hashes, out_dir):
    fields = [k for k in records[0] if k not in ARRAY_FIELDS]
    meta_rows, raw_rows = [], []
    gas_count = {"CH4": 0, "CO2": 0}

    for panel_id, r in enumerate(flagged, start=1):
        gas = r["Gas"]
        letter = panel_letter(gas_count[gas])
        gas_count[gas] += 1

        panel_info = {"Panel": panel_id, "Panel_Letter": f"{letter})"}
        meta_rows.append({**panel_info, **{k: r[k] for k in fields}})

        for i, xx in enumerate(r["x"]):
            in_window = bool(r["mask"][i])
            raw_rows.append({
                **panel_info,
                "Campaign": r["Campaign"],
                "Plot": r["Plot"],
                "Deployment_ID": r["Deployment_ID"],
                "Gas": gas,
                "Time_s": xx,
                "Concentration": r["y"][i],
                "Concentration_Units": CONC_UNIT[gas],
                "In_OLS_Window": in_window,
                "OLS_Prediction": r["pred"][i] if in_window else np.nan,
                "Analyzer_Status": r["err"][i],
            })

    pd.DataFrame(meta_rows).to_csv(out_dir / "panel_metadata.csv", index=False)
    pd.DataFrame(raw_rows).to_csv(out_dir / "raw_plotting_data.csv", index=False)
    pd.DataFrame([{k: r[k] for k in fields} for r in records]).to_csv(
        out_dir / "all_selected_fits.csv", index=False
    )
    pd.DataFrame(
        omissions, columns=["Campaign", "Plot", "Deployment_ID", "Reason"]
    ).to_csv(out_dir / "omissions.csv", index=False)
    pd.DataFrame(hashes).to_csv(out_dir / "input_checksums.csv", index=False)


# ============================================================
# 5. FORMATTING HELPERS
# ============================================================

def format_flux(value):
    if not np.isfinite(value):
        return "NA"
    a = abs(value)
    sign = "−" if value < 0 else ""
    if a >= 100:
        return f"{sign}{a:,.0f}"
    if a >= 10:
        return f"{sign}{a:.1f}"
    if a >= 1:
        return f"{sign}{a:.2f}"
    return f"{sign}{a:.3f}"


PANEL_STATUS_OVERRIDE = {
    ("C2", 10, "ID_test_108/REP_1", "CH4"):
        "Code 36: dead band;\ncode 4: post-dead-band window.",
}


def colored_flag_lines(reason, r=None):
    mapping = {
        "negative flux": ("Negative flux", NEGATIVE_COLOR),
        "export R2 < 0.25": ("R² < 0.25", OTHER_FLAG_COLOR),
        "|Fo| < reference MDF": ("|F₀| < MDF", OTHER_FLAG_COLOR),
        "CH4 campaign maximum": ("Campaign max", MAXIMUM_COLOR),
        "OLS/Fo disagreement": ("OLS/F₀ diff.", OTHER_FLAG_COLOR),
    }


    result = []
    for item in map(str.strip, reason.split(";")):
        if not item:
            continue
        if item.startswith("status "):
            key = (
                (r["Campaign"], r["Plot"], r["Deployment_ID"], r["Gas"])
                if r is not None else None
            )
            if key in PANEL_STATUS_OVERRIDE:
                result.append((PANEL_STATUS_OVERRIDE[key], STATUS_COLOR))
                continue
            codes = item.split()[1]
            period = "pre-fit" if "before fit window" in item else "fit"
            result.append((f"Status {codes} ({period})", STATUS_COLOR))
        else:
            result.append(mapping.get(item, (item, OTHER_FLAG_COLOR)))
    return result


def format_y_axis(ax, ymin, ymax):
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))

    if max(abs(ymin), abs(ymax)) >= 70000:
        # Show 100,000 instead of 100k.
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda value, _: f"{value:,.0f}")
        )
    else:
        # Keep the original formatting for smaller values.
        fmt = ScalarFormatter(useOffset=False)
        fmt.set_scientific(False)
        ax.yaxis.set_major_formatter(fmt)


def time_legend_labels(group):
    def common(values):
        values = np.asarray(values, dtype=float)
        return values[0] if np.allclose(values, values[0]) else None

    first = common([np.nanmin(r["x"]) for r in group])
    dead = common([r["DeadBand"] for r in group])
    start = common([r["Window_Start"] for r in group])
    end = common([r["Window_End"] for r in group])

    dead_label = (
        f"Dead band ({first:g}–{dead:g} s)"
        if first is not None and dead is not None else "Dead band"
    )
    fit_label = (
        f"OLS fit ({start:g}–{end:g} s)"
        if start is not None and end is not None else "OLS fit"
    )
    return dead_label, fit_label


# ============================================================
# 6. PANEL HEADER
# ============================================================

def add_panel_header(ax, index, r):
    gas = r["Gas"]
    fonts = FONTS[gas]
    letter = f"{panel_letter(index)})"
    date_text = str(r["Date"]).strip().split()[0]

    # Scale the header offsets with the boxed letter size.
    scale = fonts["letter"] / CO2_FONTS["letter"]
    title_x = (20 + 5 * max(0, len(letter) - 2)) * scale

    ax.annotate(
        letter,
        xy=(0, 1), xycoords="axes fraction",
        xytext=(1.7 * scale, 1.8 * scale), textcoords="offset points",
        ha="left", va="bottom",
        fontsize=fonts["letter"], fontweight="bold", color="#111111",
        bbox=dict(
            boxstyle="square,pad=0.16",
            facecolor="white", edgecolor=BORDER_COLOR, linewidth=0.8,
        ),
        annotation_clip=False, clip_on=False, zorder=10,
    )

    ax.annotate(
        f"{r['Campaign']} · Plot {r['Plot']} ({date_text})\n"
        f"{r['Deployment_ID']}",
        xy=(0, 1), xycoords="axes fraction",
        xytext=(title_x, 2.0 * scale), textcoords="offset points",
        ha="left", va="bottom",
        fontsize=fonts["title"], fontweight="bold", color="#202020",
        linespacing=1.1,
        annotation_clip=False, clip_on=False, zorder=10,
    )


# ============================================================
# 7. MULTICOLOR METRICS / STATUS BADGE
# ============================================================

def add_metric_badge(ax, r, renderer):
    fonts = FONTS[r["Gas"]]
    metrics = f"F₀ = {format_flux(r['Fo'])}  |  R² = {r['Export_R2']:.2f}"
    flags = colored_flag_lines(r["Reason"], r)

    rows = [
        TextArea(metrics, textprops={
            "fontsize": fonts["metrics"],
            "color": METRICS_COLOR,
        })
    ]
    for text, color in flags:
        rows.append(TextArea(text, textprops={
            "fontsize": fonts["flag"],
            "fontweight": "bold",
            "color": color,
        }))

    content = VPacker(children=rows, align="center", pad=0, sep=0.35)

    colors = {color for _, color in flags}
    if STATUS_COLOR in colors:
        edge = STATUS_COLOR
    elif NEGATIVE_COLOR in colors:
        edge = NEGATIVE_COLOR
    elif MAXIMUM_COLOR in colors:
        edge = MAXIMUM_COLOR
    else:
        edge = "#808995"

    x, y, m = r["x"], r["y"], r["mask"]
    valid = np.isfinite(x) & np.isfinite(y)
    bad = valid & (r["err"] != 0)

    def to_pixels(xx, yy):
        return ax.transData.transform(np.column_stack((xx, yy)))

    point_sets = [
        (to_pixels(x[valid], y[valid]), 1),
        (to_pixels(x[m], r["pred"][m]), 1),
        (to_pixels(x[bad], y[bad]), 5),
    ]

    def make_box(location):
        box = AnchoredOffsetbox(
            loc=location, child=content, frameon=True,
            pad=0.22, borderpad=0.40,
            prop={"size": fonts["flag"]},
            bbox_to_anchor=(0, 0, 1, 1),
            bbox_transform=ax.transAxes,
        )
        box.patch.set_boxstyle("round,pad=0.04,rounding_size=0.13")
        box.patch.set_facecolor("white")
        box.patch.set_edgecolor(edge)
        box.patch.set_linewidth(0.65)
        box.patch.set_alpha(0.95)
        box.set_zorder(8)
        ax.add_artist(box)
        return box

    best_loc, best_score = None, float("inf")
    for loc in ("upper right", "lower right", "upper left", "lower left"):
        test_box = make_box(loc)
        bounds = test_box.get_window_extent(renderer).padded(1.5)
        score = 0

        for points, weight in point_sets:
            inside = (
                (points[:, 0] >= bounds.x0) & (points[:, 0] <= bounds.x1)
                & (points[:, 1] >= bounds.y0) & (points[:, 1] <= bounds.y1)
            )
            score += weight * np.count_nonzero(inside)

        test_box.remove()
        if score < best_score:
            best_loc, best_score = loc, score
        if score == 0:
            break

    make_box(best_loc)


# ============================================================
# 8. LEGEND
# ============================================================

def add_legend(fig, gas, group, legend_cols):
    fonts = FONTS[gas]
    dead_label, fit_label = time_legend_labels(group)
    one_hz = all(
        np.isclose(r["Median_Time_Step_s"], 1.0, atol=0.02)
        for r in group
    )
    raw_label = f"Raw {GAS_LABEL[gas]}" + (" (1 Hz)" if one_hz else "")

    handles = [
        Line2D(
            [], [], color=RAW_COLOR, linewidth=1.05,
            marker="o", markersize=4.1, markeredgewidth=0,
            label=raw_label,
        ),
        Line2D([], [], color=FIT_COLOR, linewidth=2.0, label=fit_label),
        Line2D(
            [], [], linestyle="none", marker="x", markersize=5.3,
            markeredgewidth=1.2, color=STATUS_COLOR,
            label="Nonzero analyzer status",
        ),
        Patch(
            facecolor=DEADBAND_COLOR, edgecolor="#BEC5CB",
            linewidth=0.65, label=dead_label,
        ),
        Patch(
            facecolor=FIT_WIN_COLOR, edgecolor="#BCCFBE",
            linewidth=0.65, label="Fit window",
        ),
    ]

    legend = fig.legend(
        handles=handles, loc="upper center",
        bbox_to_anchor=(0.5, 0.993),
        ncol=legend_cols, fontsize=fonts["legend"],
        frameon=True, fancybox=True, framealpha=1.0,
        borderaxespad=0, borderpad=0.43, labelspacing=0.35,
        handlelength=1.65, handletextpad=0.46, columnspacing=1.20,
    )
    legend.get_frame().set_facecolor("#FBFCFD")
    legend.get_frame().set_edgecolor("#CFD5DA")
    legend.get_frame().set_linewidth(0.7)
    return legend


# ============================================================
# 9. CREATE CH4 / CO2 FIGURE
# ============================================================

def create_gas_figure(gas, flagged, out_dir, dpi=DEFAULT_DPI, save_pdf=False):
    group = [r for r in flagged if r["Gas"] == gas]
    if not group:
        print(f"No flagged panels for {gas}.")
        return

    fonts = FONTS[gas]
    n = len(group)
    ncols = min(GAS_COLUMNS[gas], n)
    nrows = (n + ncols - 1) // ncols

    if gas == "CH4":
        # More space for the larger titles, tick labels and badges.
        fig_w = max(6.5, 2.95 * ncols + 0.54)
        legend_cols = 3 if ncols == 3 else 2
        fig_h = 2.36 * nrows + 1.10
        left_in = 0.80
        bottom_in = 0.58
        header_clearance_in = 0.54
        ylabel_x_in = 0.10
    else:
        # Keep the original CO2 layout and closer y-label position.
        fig_w = max(5.7, 2.65 * ncols + 0.42)
        legend_cols = 5 if fig_w >= 10.5 else 3
        legend_extra = 0.0 if legend_cols == 5 else 0.21
        fig_h = 2.12 * nrows + 0.78 + legend_extra
        left_in = 0.68
        bottom_in = 0.48
        header_clearance_in = 0.48
        ylabel_x_in = 0.25

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=120)
    try:
        legend = add_legend(fig, gas, group, legend_cols)

        # Measure the legend before positioning the first row.
        fig.canvas.draw()
        legend_bottom = legend.get_window_extent(
            fig.canvas.get_renderer()
        ).transformed(fig.transFigure.inverted()).y0

        left = left_in / fig_w
        right = 1.0 - 0.13 / fig_w
        bottom = bottom_in / fig_h
        top = legend_bottom - header_clearance_in / fig_h

        grid = fig.add_gridspec(
            nrows, ncols,
            left=left, right=right, bottom=bottom, top=top,
            wspace=PANEL_WSPACE, hspace=PANEL_HSPACE,
        )

        xmin = min(0.0, min(float(np.nanmin(r["x"])) for r in group))
        xmax = max(float(np.nanmax(r["x"])) for r in group)
        xpad = max(0.8, 0.009 * (xmax - xmin))
        standard_ticks = xmin == 0 and 118 <= xmax <= 122
        badge_jobs = []

        for idx, r in enumerate(group):
            row, col = divmod(idx, ncols)
            ax = fig.add_subplot(grid[row, col])

            x, y, m = r["x"], r["y"], r["mask"]
            bad = (r["err"] != 0) & np.isfinite(x) & np.isfinite(y)

            ax.axvspan(
                np.nanmin(x), r["DeadBand"],
                color=DEADBAND_COLOR, linewidth=0, zorder=0,
            )
            ax.axvspan(
                r["Window_Start"], r["Window_End"],
                color=FIT_WIN_COLOR, linewidth=0, zorder=0,
            )
            ax.axvline(
                r["DeadBand"], color="#858585",
                linestyle="--", linewidth=0.7, zorder=1,
            )

            ax.plot(
                x, y, color=RAW_COLOR, marker="o", markersize=2.15,
                markeredgewidth=0, linewidth=0.78, alpha=0.82, zorder=2,
            )
            ax.plot(
                x[m], r["pred"][m], color=FIT_COLOR,
                linewidth=1.65, zorder=3,
            )
            if np.any(bad):
                ax.scatter(
                    x[bad], y[bad], marker="x", s=14,
                    linewidths=0.95, color=STATUS_COLOR, zorder=4,
                )

            y_show = np.r_[y[np.isfinite(y)], r["pred"][m]]
            ymin, ymax = float(y_show.min()), float(y_show.max())
            span = ymax - ymin
            if span == 0:
                span = max(abs(ymin) * 0.001, 0.01)
            ax.set_ylim(ymin - 0.08 * span, ymax + 0.10 * span)
            format_y_axis(ax, ymin, ymax)

            ax.set_xlim(xmin - xpad, xmax + xpad)
            if standard_ticks:
                ax.set_xticks([0, 30, 60, 90, 120])
            else:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=4))

            # Only the bottom occupied panel in each column gets an x-label.
            is_column_end = idx + ncols >= n
            ax.tick_params(
                axis="both", which="major",
                direction="out", length=2.5, width=0.70, pad=2.0,
                labelsize=fonts["tick"], top=False, right=False,
                labelbottom=is_column_end,
            )
            if is_column_end:
                ax.set_xlabel(
                    "Elapsed time (s)",
                    fontsize=fonts["axis_label"],
                    fontweight="bold", labelpad=2.4,
                )

            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color(BORDER_COLOR)
                spine.set_linewidth(0.75)

            add_panel_header(ax, idx, r)
            badge_jobs.append((ax, r))

        fig.text(
            ylabel_x_in / fig_w, (bottom + top) / 2,
            f"{GAS_LABEL[gas]} concentration ({CONC_UNIT[gas]})",
            rotation=90, ha="center", va="center",
            fontsize=fonts["axis_label"], fontweight="bold",
        )

        # Badge placement uses final panel dimensions and actual text size.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax, r in badge_jobs:
            add_metric_badge(ax, r, renderer)

        stem = out_dir / f"Figure_S1_{gas}_panels"
        fig.savefig(stem.with_suffix(".png"), dpi=dpi)
        fig.savefig(
            stem.with_suffix(".tif"), format="tiff", dpi=dpi,
            pil_kwargs={"compression": "tiff_lzw"},
        )
        if save_pdf:
            fig.savefig(stem.with_suffix(".pdf"), format="pdf")

        print(f"Saved {stem.name}: {n} panels ({ncols} columns × {nrows} rows).")

    finally:
        plt.close(fig)


# ============================================================
# 10. CLI / NOTEBOOK ENTRY POINT
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Create CH4 and CO2 multipanel chamber-trace figures."
    )
    parser.add_argument("--inputs", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    parser.add_argument("--pdf", action="store_true", default=SAVE_PDF)

    # Ignore notebook kernel arguments such as "-f kernel.json".
    args, _ = parser.parse_known_args()

    if args.dpi <= 0:
        parser.error("--dpi must be positive.")

    input_dir = resolve_inputs_dir(args.inputs)
    args.out.mkdir(parents=True, exist_ok=True)

    records, flagged, omissions, hashes = load_and_process_records(input_dir)
    export_audit_tables(records, flagged, omissions, hashes, args.out)

    for gas in ("CH4", "CO2"):
        create_gas_figure(
            gas, flagged, args.out,
            dpi=args.dpi, save_pdf=args.pdf,
        )

    print(f"Output directory: {args.out.resolve()}")


if __name__ == "__main__":
    main()
