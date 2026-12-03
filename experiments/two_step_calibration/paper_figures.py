"""Matplotlib figures of the two-step calibration paper material (data are prepared elsewhere).

Shared model labels/colours live here so that tables and figures agree. Each ``plot_*`` function
takes ready-made DataFrames and writes <base>.pdf and <base>.png (300 dpi).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODEL_ORDER = ["chromagrt_standard", "chromagrt_condition_shift", "chromagrt_condition_shift_reduced",
               "graphormer_rt"]
MODEL_LABELS = {
    "chromagrt_standard": "ChromaGRT (standard)",
    "chromagrt_condition_shift": r"ChromaGRT (det. norm.; $p_{\mathrm{T}}=0.50$)",
    "chromagrt_condition_shift_reduced": r"ChromaGRT (det. norm.; $p_{\mathrm{T}}=0.50$; reduced metadata)",
    "graphormer_rt": "Graphormer-RT",
}
MODEL_COLORS = {  # Okabe-Ito, as in the manuscript figures
    "chromagrt_standard": "#0072B2",
    "chromagrt_condition_shift": "#D55E00",
    "chromagrt_condition_shift_reduced": "#CC79A7",
    "graphormer_rt": "#009E73",
}
MODEL_MARKERS = {"chromagrt_standard": "o", "chromagrt_condition_shift": "^",
                 "chromagrt_condition_shift_reduced": "D", "graphormer_rt": "s"}
STRATEGY_LINESTYLE = {"random": "-", "stratified": "--"}
STRATEGY_LABEL = {"random": "random anchors", "stratified": "stratified anchors"}
DPI = 300


def _apply_style():
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42, "mathtext.default": "regular",
    })


def _save(fig, base: Path):
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_learning_curve(curve, oracle, base: Path):
    """Two panels (nMAE, MAE) versus number of anchors.

    curve: columns model, strategy, n_anchor (0 = uncalibrated), MAE, MAE_sd, nMAE, nMAE_sd.
    oracle: columns model, MAE, nMAE (dotted horizontal line per model).
    """
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    panels = [("nMAE", "nMAE (% of gradient length)"), ("MAE", "MAE (s)")]
    for ax, (metric, ylabel) in zip(axes, panels):
        for model in MODEL_ORDER:
            color = MODEL_COLORS[model]
            for strategy, linestyle in STRATEGY_LINESTYLE.items():
                part = curve[(curve.model == model) & (curve.strategy == strategy)].sort_values("n_anchor")
                ax.plot(part.n_anchor, part[metric], linestyle, color=color, marker=MODEL_MARKERS[model],
                        markersize=3.2, linewidth=1.2)
                if strategy == "random":  # one band per model keeps the panel readable
                    ax.fill_between(part.n_anchor, part[metric] - part[f"{metric}_sd"],
                                    part[metric] + part[f"{metric}_sd"], color=color, alpha=0.10, linewidth=0)
            level = float(oracle.loc[oracle.model == model, metric].iloc[0])
            ax.axhline(level, color=color, linestyle=":", linewidth=1.0)
        ax.set_xlabel("Number of anchors (0 = uncalibrated)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(sorted(curve.n_anchor.unique()))
        ax.set_ylim(bottom=0)
    handles = [plt.Line2D([], [], color=MODEL_COLORS[m], marker=MODEL_MARKERS[m], markersize=3.2,
                          linewidth=1.2, label=MODEL_LABELS[m]) for m in MODEL_ORDER]
    handles += [plt.Line2D([], [], color="0.3", linestyle=STRATEGY_LINESTYLE[s], label=STRATEGY_LABEL[s])
                for s in STRATEGY_LINESTYLE]
    handles.append(plt.Line2D([], [], color="0.3", linestyle=":", label="oracle (in-sample fit)"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout()
    _save(fig, base)


def _marker_area(n_rows):
    return 6 + 14 * np.log10(np.asarray(n_rows, dtype=float))


LABEL_OFFSETS = [(3, 3), (3, -8), (-24, 3), (-24, -8), (8, 12), (8, -14), (-26, 12), (-26, -14),
                 (14, 20), (14, -22), (-30, 20), (-30, -22), (22, 28), (-34, 28), (24, -28), (-36, -28),
                 (30, 14), (30, -10), (-40, 8), (-40, -14)]  # points


def _place_labels(fig, ax, hot, highlight):
    """Annotate each marked point at the first candidate offset whose text overlaps no other label
    or marked marker; offsets beyond the marker get a thin leader line."""
    renderer = fig.canvas.get_renderer()
    scale = fig.dpi / 72
    pixels = ax.transData.transform(hot[["raw_MAE", "cal_MAE"]].to_numpy())
    obstacles = [(x - 5 * scale, y - 5 * scale, x + 5 * scale, y + 5 * scale) for x, y in pixels]
    obstacles.append(tuple(ax.texts[0].get_window_extent(renderer).extents))  # "Lower MAE" text
    for (_, row), (x, y) in sorted(zip(hot.iterrows(), pixels), key=lambda item: -item[1][1]):
        for offset in LABEL_OFFSETS:
            note = ax.annotate(highlight[row.dir_id], (row.raw_MAE, row.cal_MAE), xytext=offset,
                               textcoords="offset points", fontsize=5.5)
            box = note.get_window_extent(renderer).extents
            clash = any(box[0] < o[2] and o[0] < box[2] and box[1] < o[3] and o[1] < box[3] for o in obstacles)
            if not clash or offset == LABEL_OFFSETS[-1]:
                obstacles.append(tuple(box))
                if offset != LABEL_OFFSETS[0]:  # leader line from the point to the label
                    centre = ax.transData.inverted().transform([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
                    ax.annotate("", (row.raw_MAE, row.cal_MAE), xytext=centre, textcoords="data",
                                arrowprops=dict(arrowstyle="-", linewidth=0.4, color="0.3",
                                                shrinkA=0, shrinkB=3), zorder=1)
                break
            note.remove()


def plot_condition_mae(points, base: Path, highlight: dict, limits: tuple, n_anchor: int):
    """One log-log panel per model: uncalibrated (x) vs calibrated (y) MAE per dataset.

    points: columns model, dir_id, n_rows, raw_MAE, cal_MAE.
    highlight: dir_id -> short label for datasets to mark and annotate.
    limits: common (low, high) of both log axes; must cover all raw and calibrated MAEs.
    """
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(5.4, 5.6), sharex=True, sharey=True)
    axes = axes.ravel()
    ticks = [t for t in (3, 10, 30, 100, 300, 1000, 3000) if limits[0] <= t <= limits[1]]
    hot_points = []
    for ax, model in zip(axes, MODEL_ORDER):
        part = points[points.model == model]
        color = MODEL_COLORS[model]
        marked = part.dir_id.isin(highlight)
        ax.plot(limits, limits, "--", color="0.45", linewidth=0.9)
        rest = part[~marked]
        ax.scatter(rest.raw_MAE, rest.cal_MAE, s=_marker_area(rest.n_rows), color=color, alpha=0.5,
                   edgecolor=color, linewidth=0.4, marker=MODEL_MARKERS[model])
        hot = part[marked]
        ax.scatter(hot.raw_MAE, hot.cal_MAE, s=_marker_area(hot.n_rows), facecolor=color, alpha=0.9,
                   edgecolor="black", linewidth=1.0, marker=MODEL_MARKERS[model])
        hot_points.append((ax, hot))
        improved = int((part.cal_MAE < part.raw_MAE).sum())
        ax.text(0.03, 0.97, f"Lower MAE: {improved}/{len(part)}", transform=ax.transAxes,
                va="top", fontsize=6.5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(limits)
        ax.set_ylim(limits)
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.set_yticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.grid(color="0.9", linewidth=0.5)
        ax.set_title(MODEL_LABELS[model].replace("; reduced", ";\nreduced"), fontsize=7)  # fit panel width
        ax.set_aspect("equal")
    for ax in axes[2:]:
        ax.set_xlabel("Uncalibrated MAE (s)")
    for ax in axes[::2]:
        ax.set_ylabel(f"Calibrated MAE (s), {n_anchor} anchors")
    fig.tight_layout()
    for ax, hot in hot_points:  # needs the final layout to measure text extents
        _place_labels(fig, ax, hot, highlight)
    _save(fig, base)
