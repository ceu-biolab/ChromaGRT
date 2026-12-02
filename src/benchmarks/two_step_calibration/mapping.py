"""Anchor-based monotone quadratic calibration of predicted retention times.

Source: step 2 of "2-step", Kretschmer, Harrieder, Witting & Boecker, "Times are
changing but order matters: transferable prediction of small-molecule liquid
chromatography retention times", Nat. Methods 23, 2219-2229 (2026),
doi:10.1038/s41592-026-03243-2. Reference implementation: `mapping.py`
(class `LADModel`) in https://github.com/boecker-lab/2-step (commit 41a4233),
released under the GNU Affero General Public License v3. This module is an
independent reimplementation, not a copy.

Kept from the original:
  - quadratic basis {1, x, x^2};
  - LAD (median) regression solved as a linear program;
  - discard anchors whose absolute LAD residual is > 2 x the median absolute
    residual (kept if <=, inclusive);
  - OLS refit on the kept anchors; fall back to the LAD fit if the OLS refit is
    rejected or there are <= 3 kept anchors.

Changed:
  1. The original constrains all coefficients (intercept included) to be
     non-negative. Here coefficients are free and the mapping is constrained
     on the prediction domain [x_lo, x_hi] only:
       a. positive monotonicity, f'(x) = c1 + 2 c2 x >= 0, enforced at both
          endpoints (sufficient, since f' is linear);
       b. non-negative retention times, f(x_lo) >= 0 (with a., f >= 0 on the
          whole domain).
     This allows a negative intercept (pure time shift) and
     concave-but-increasing fits, while never predicting a negative RT.
  2. The original rejects the OLS refit if any coefficient is negative; here it
     is rejected only if it violates constraint a. ("lad(non_monotone)") or
     b. ("lad(negative)").
  3. Solver: scipy.optimize.linprog(method="highs") instead of PuLP; OLS via
     numpy.linalg.lstsq instead of statsmodels.
  4. The input score is a direct RT prediction instead of a retention order
     index.

Units are the caller's responsibility (fit in minutes, say).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog


def _design(x):
    x = np.asarray(x, float)
    return np.stack([np.ones_like(x), x, x**2], axis=1)


def _is_monotone(c, lo, hi):
    """f'(x) = c1 + 2 c2 x >= 0 on [lo, hi]; f' is linear, so endpoints suffice."""
    return bool((c[1] + 2 * c[2] * lo >= 0) and (c[1] + 2 * c[2] * hi >= 0))


def _is_non_negative(c, lo):
    """f(lo) >= 0; together with monotonicity, f >= 0 on [lo, hi]."""
    return bool(c[0] + c[1] * lo + c[2] * lo**2 >= 0)


def _lad_fit(x, y, lo, hi):
    """min sum|y - Bc| as an LP, subject to c1 + 2 c2 xe >= 0 for xe in {lo, hi}
    (monotonicity) and c0 + c1 lo + c2 lo^2 >= 0 (non-negative RT)."""
    B = _design(x)
    n, p = B.shape
    cost = np.r_[np.zeros(p), np.ones(n)]
    eye = np.eye(n)
    A_ub = np.block([[-B, -eye], [B, -eye]])  # |y - Bc| <= u
    b_ub = np.r_[-y, y]
    monotone = [np.r_[0, -1, -2 * xe, np.zeros(n)] for xe in (lo, hi)]  # -f'(xe) <= 0
    non_negative = np.r_[-1, -lo, -lo**2, np.zeros(n)]                   # -f(lo) <= 0
    A_ub = np.vstack([A_ub, *monotone, non_negative])
    b_ub = np.r_[b_ub, 0.0, 0.0, 0.0]
    bounds = [(None, None)] * p + [(0, None)] * n
    res = linprog(cost, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"LAD fit failed: {res.message}")
    return res.x[:p]


def fit_monotone_quadratic(x_anchor, y_anchor, x_domain):
    """Fit y ~ c0 + c1 x + c2 x^2, non-decreasing and non-negative on the range of x_domain.

    LAD -> drop anchors with |res| > 2 * median|res| -> OLS (kept only if it
    satisfies both constraints and > 3 anchors remain). Returns (coefficients (3,), info dict).
    """
    x_anchor = np.asarray(x_anchor, float)
    y_anchor = np.asarray(y_anchor, float)
    ok = np.isfinite(x_anchor) & np.isfinite(y_anchor)
    x, y = x_anchor[ok], y_anchor[ok]
    x_domain = np.asarray(x_domain, float)
    lo, hi = float(np.nanmin(x_domain)), float(np.nanmax(x_domain))

    c_lad = _lad_fit(x, y, lo, hi)
    res = np.abs(y - _design(x) @ c_lad)
    keep = res <= 2 * np.median(res)
    info = {
        "n_anchor": int(ok.sum()), "n_ols": int(keep.sum()), "used": "ols",
        "lad_coefficients": c_lad, "ols_coefficients": None,
        "kept": keep, "finite": ok, "domain": (lo, hi),
    }
    if keep.sum() <= 3:
        info["used"] = "lad(ols_failed)"
        return c_lad, info
    c_ols, *_ = np.linalg.lstsq(_design(x[keep]), y[keep], rcond=None)
    info["ols_coefficients"] = c_ols
    if not _is_monotone(c_ols, lo, hi):
        info["used"] = "lad(non_monotone)"
        return c_lad, info
    if not _is_non_negative(c_ols, lo):
        info["used"] = "lad(negative)"
        return c_lad, info
    return c_ols, info


def apply_mapping(coefficients, x):
    """Evaluate the fitted quadratic at x."""
    return _design(x) @ np.asarray(coefficients, float)
