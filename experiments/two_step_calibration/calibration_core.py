"""System-level anchor calibration, independent of where the predictions come from.

Metrics, the monotone-quadratic fit in minutes, per-system row builders and `run_system`
(anchor draws x models for one system). The anchor seed key is supplied by the caller through
`anchor_ids_for`, so each experiment script keeps its own key. All RT are in seconds; fits run
in minutes. Scenario-specific loading and the CLI live in run_kfold_calibration.py.
"""
import subprocess
from pathlib import Path

import numpy as np

from src.benchmarks.two_step_calibration import apply_mapping, fit_monotone_quadratic

SECONDS_PER_MINUTE = 60
BAD_FIT_FLAGS = ("lad(non_monotone)", "lad(negative)")
PLOT_N_ANCHOR = 15
METRICS = ["MAE", "RMSE", "MRE", "bias", "nMAE"]
KEY_COLUMNS = ["fold", "cc_id", "dir_id", "model"]
REPS_COLUMNS = [*KEY_COLUMNS, "strategy", "n_anchor", "rep", "status", "n_rows", "n_eval",
                "gradient_seconds", "used", "n_ols",
                *[f"{kind}_{m}" for kind in ("raw", "cal") for m in METRICS]]
SYSTEMS_COLUMNS = [*KEY_COLUMNS, "n_rows", "gradient_seconds", "spearman",
                   *[f"raw_{m}" for m in METRICS], *[f"oracle_{m}" for m in METRICS], "oracle_used"]


# ---------------------------------------------------------------- metrics and calibration

def error_metrics(predicted, observed, gradient_seconds):
    """MAE, RMSE (s), MRE (%), bias = mean(pred - obs) (s), nMAE (% of gradient; NaN if unknown)."""
    predicted, observed = np.asarray(predicted, float), np.asarray(observed, float)
    error = predicted - observed
    mae = np.abs(error).mean()
    return {"MAE": mae, "RMSE": np.sqrt((error ** 2).mean()),
            "MRE": (100 * np.abs(error) / observed).mean(), "bias": error.mean(),
            "nMAE": 100 * mae / gradient_seconds}


def fit_in_minutes(anchor_pred, anchor_rt, domain_pred):
    """fit_monotone_quadratic on second-valued inputs, working in minutes."""
    return fit_monotone_quadratic(np.asarray(anchor_pred) / SECONDS_PER_MINUTE,
                                  np.asarray(anchor_rt) / SECONDS_PER_MINUTE,
                                  np.asarray(domain_pred) / SECONDS_PER_MINUTE)


def calibrate(coefficients, pred_rt):
    """Apply a minutes-fitted mapping to second-valued predictions."""
    return apply_mapping(coefficients, np.asarray(pred_rt) / SECONDS_PER_MINUTE) * SECONDS_PER_MINUTE


def prefixed(metrics, prefix):
    return {f"{prefix}_{name}": value for name, value in metrics.items()}


def nan_metrics(prefix):
    return {f"{prefix}_{name}": np.nan for name in METRICS}


def calibration_row(system_rows, anchor_ids, gradient_seconds):
    """Fit on anchors, score raw vs calibrated on the other rows. Returns (row dict, plot payload)."""
    is_anchor = system_rows.index.isin(anchor_ids)
    anchors, evaluation = system_rows[is_anchor], system_rows[~is_anchor]
    coefficients, info = fit_in_minutes(anchors["pred_rt"], anchors["rt"], system_rows["pred_rt"])
    observed = evaluation["rt"].to_numpy()
    raw = error_metrics(evaluation["pred_rt"], observed, gradient_seconds)
    cal = error_metrics(calibrate(coefficients, evaluation["pred_rt"]), observed, gradient_seconds)
    row = {"status": "ok", "n_eval": len(evaluation), "used": info["used"],
           "n_ols": info.get("n_ols", np.nan), **prefixed(raw, "raw"), **prefixed(cal, "cal")}
    return row, (info, anchors, evaluation, raw, cal)


def skipped_row(n_rows):
    return {"status": "skipped", "n_eval": np.nan, "used": "", "n_ols": np.nan,
            **nan_metrics("raw"), **nan_metrics("cal")}


def system_summary_row(system_rows, gradient_seconds):
    """Raw metrics on all rows, Spearman rho and the in-sample oracle quadratic."""
    coefficients, info = fit_in_minutes(system_rows["pred_rt"], system_rows["rt"], system_rows["pred_rt"])
    observed = system_rows["rt"].to_numpy()
    raw = error_metrics(system_rows["pred_rt"], observed, gradient_seconds)
    oracle = error_metrics(calibrate(coefficients, system_rows["pred_rt"]), observed, gradient_seconds)
    spearman = system_rows["pred_rt"].corr(system_rows["rt"], method="spearman")
    return {"n_rows": len(system_rows), "gradient_seconds": gradient_seconds, "spearman": spearman,
            **prefixed(raw, "raw"), **prefixed(oracle, "oracle"), "oracle_used": info["used"]}


def save_fit_plot(plot_dir, fold, model, strategy, dir_id, rep, payload):
    from experiments.two_step_calibration.plots import plot_calibration_fit
    info, anchors, evaluation, raw, cal = payload
    minutes = lambda series: series.to_numpy() / SECONDS_PER_MINUTE
    finite = info["finite"]
    plot_calibration_fit(
        Path(plot_dir) / f"fold{fold}_{model}_{strategy}_{dir_id}_rep{rep}",
        minutes(anchors["pred_rt"])[finite], minutes(anchors["rt"])[finite], info["kept"],
        minutes(evaluation["pred_rt"]), minutes(evaluation["rt"]),
        info["lad_coefficients"], info["ols_coefficients"], info["domain"], info["used"],
        [f"fold {fold}, {dir_id}, {model} ({strategy})", f"{len(anchors)} anchors",
         f"MAE {raw['MAE']:.0f} -> {cal['MAE']:.0f} s ({info['used']})"])


# ---------------------------------------------------------------- checks and gradients

def check_models_agree(fold, frames):
    """Identical molecule_id sets and rt per molecule_id (atol 0.01 s) across models."""
    names = list(frames)
    reference = frames[names[0]]
    assert reference.index.is_unique, f"fold {fold}: duplicated molecule_id"
    for name in names[1:]:
        other = frames[name]
        assert set(other.index) == set(reference.index), f"fold {fold}: {name} molecule_ids differ"
        np.testing.assert_allclose(other.loc[reference.index, "rt"], reference["rt"],
                                   rtol=0, atol=0.01, err_msg=f"fold {fold}: {name} rt differs")


def gradient_seconds_by_dir(frame, time_columns, by=("dir_id",)):
    """Max non-null `t [min]_N` per group `by` (values are seconds despite the name)."""
    frame = frame.assign(gradient_seconds=frame[time_columns].max(axis=1))
    return frame.groupby(list(by), as_index=False)["gradient_seconds"].max()


# ---------------------------------------------------------------- main loop

def run_system(fold, cc_id, dir_id, system_by_model, gradient_seconds, args, anchor_ids_for):
    """Rows for calibration_reps and systems for one fold x system, over all models.

    anchor_ids_for(system_rows, dir_id, rep, n_anchor, strategy) returns the anchor molecule_ids;
    it owns the seed key, so it decides which anchors are drawn.
    """
    """Rows for calibration_reps and systems for one fold x system, over all models."""
    rep_rows, system_rows_out = [], []
    n_rows = len(next(iter(system_by_model.values())))
    for model, system_rows in system_by_model.items():
        system_rows_out.append({"fold": fold, "cc_id": cc_id, "dir_id": dir_id, "model": model,
                                **system_summary_row(system_rows, gradient_seconds)})
    for strategy in args.strategies:
        for n_anchor in args.n_anchors:
            for rep in range(args.reps):
                shared_anchors = None  # both strategies use only ids / observed RT: same anchors for all models
                if n_rows >= n_anchor + args.n_eval_min:
                    first = next(iter(system_by_model.values()))
                    shared_anchors = anchor_ids_for(first, dir_id, rep, n_anchor, strategy)
                for model, system_rows in system_by_model.items():
                    key = {"fold": fold, "cc_id": cc_id, "dir_id": dir_id, "model": model,
                           "strategy": strategy, "n_anchor": n_anchor, "rep": rep,
                           "n_rows": n_rows, "gradient_seconds": gradient_seconds}
                    if n_rows < n_anchor + args.n_eval_min:
                        rep_rows.append({**key, **skipped_row(n_rows)})
                        continue
                    anchor_ids = shared_anchors
                    row, payload = calibration_row(system_rows, anchor_ids, gradient_seconds)
                    rep_rows.append({**key, **row})
                    if (args.plot_dir and rep == 0 and n_anchor == PLOT_N_ANCHOR
                            and row["used"] in BAD_FIT_FLAGS):
                        save_fit_plot(args.plot_dir, fold, model, strategy, dir_id, rep, payload)
    return rep_rows, system_rows_out


# ---------------------------------------------------------------- reporting

def git_state():
    run = lambda *cmd: subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
    return {"commit": run("git", "rev-parse", "HEAD"),
            "dirty": bool(run("git", "status", "--porcelain", "--untracked-files=no"))}


def print_sanity(reps, n_anchor=PLOT_N_ANCHOR):
    """Row-weighted raw vs calibrated MAE (averaged over reps) and `used` counts at one n_anchor."""
    ok = reps[(reps.status == "ok") & (reps.n_anchor == n_anchor)]
    print(f"\nSanity check, n_anchor={n_anchor} (row-weighted MAE, mean over reps)")
    for (model, strategy), group in ok.groupby(["model", "strategy"]):
        weighted = {}
        for kind in ("raw", "cal"):
            per_rep = group.groupby("rep").apply(
                lambda g: (g.n_eval * g[f"{kind}_MAE"]).sum() / g.n_eval.sum(), include_groups=False)
            weighted[kind] = per_rep.mean()
        print(f"  {model:26s} {strategy:10s} raw {weighted['raw']:6.1f} s -> cal {weighted['cal']:6.1f} s | "
              f"used: {group.used.value_counts().to_dict()}")
