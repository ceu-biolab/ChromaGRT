"""Diagnostic figure for one anchor calibration fit (matplotlib only)."""
from pathlib import Path

import numpy as np

# Okabe-Ito
BLUE, ORANGE, GREEN, VERMILLION, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#BBBBBB"


def _quadratic(coefficients, x):
    return coefficients[0] + coefficients[1] * x + coefficients[2] * x**2


def plot_calibration_fit(path_stem, anchors_x, anchors_y, kept, evaluation_x, evaluation_y,
                         lad_coefficients, ols_coefficients, domain, used, label):
    """Save `{path_stem}.png` (300 dpi). All RT arrays in minutes.

    kept: bool mask over anchors (False = dropped by the 2 x median rule).
    ols_coefficients: None if no OLS refit was computed.
    label: text lines for the annotation box.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    anchors_x, anchors_y, kept = map(np.asarray, (anchors_x, anchors_y, kept))
    lo, hi = domain
    grid = np.linspace(lo, hi, 200)
    ols_rejected = used in ("lad(non_monotone)", "lad(negative)")
    with plt.rc_context({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelsize": 8, "legend.fontsize": 7, "legend.frameon": False}):
        fig, ax = plt.subplots(figsize=(3.5, 3.0))
        ax.scatter(evaluation_x, evaluation_y, s=4, color=GREY, alpha=0.5, lw=0,
                   label="evaluation")
        ax.scatter(anchors_x[kept], anchors_y[kept], s=14, color=BLUE, label="anchor (kept)", zorder=3)
        ax.scatter(anchors_x[~kept], anchors_y[~kept], s=14, facecolors="none", edgecolors=BLUE,
                   label="anchor (dropped)", zorder=3)
        ax.plot(grid, grid, "--", color="0.5", lw=0.7, label="identity")
        ax.plot(grid, _quadratic(lad_coefficients, grid), color=VERMILLION, lw=1.2, label="LAD")
        if ols_coefficients is not None:
            ax.plot(grid, _quadratic(ols_coefficients, grid), color=GREEN, lw=1.2,
                    ls=":" if ols_rejected else "-",
                    label=f"OLS (rejected: {used[4:-1].replace('_', '-')})" if ols_rejected else "OLS (used)")
        for edge in domain:
            ax.axvline(edge, color="0.6", lw=0.5)
        ax.set_xlabel("Predicted RT (min)")
        ax.set_ylabel("Observed RT (min)")
        ax.text(0.97, 0.03, "\n".join(label), transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7, bbox={"boxstyle": "round", "fc": "white", "ec": "0.8", "alpha": 0.9})
        ax.legend(loc="upper left")
        fig.tight_layout()
        path_stem = Path(path_stem)
        fig.savefig(path_stem.with_suffix(".png"), dpi=300)
        plt.close(fig)
