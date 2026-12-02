"""Scratch: anchor calibration of ChromaGRT CC-fold test predictions.

Run from the repo root:
    python -m experiments.two_step_calibration.scratch_cc_fold --fold 0 [--anchor-strategy both] [--plot-dir DIR]

Anchors are selected by molecule_id (see select_anchor_ids). With
--anchor-strategy random they are identical across models; with stratified they
are bins of each model's own predicted RT, hence model-specific.
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmarks.two_step_calibration import (
    apply_mapping, fit_monotone_quadratic, select_anchor_ids)

RUNS = {
    "standard": "logs/lr_reduce_5e5_standardized_d005_tanaka_cc_20260914_074934/fold_{k}/*/Results.tsv",
    "condition_shift": "logs/tanaka_block_dropout_p050_d005_cc_20260924_182143/fold_{k}/*/Results.tsv",
}
SECONDS_PER_MINUTE = 60


def load_fold_predictions(fold):
    """One DataFrame per model, indexed by molecule_id (columns: rt, pred_rt, dir_id)."""
    predictions = {}
    for model_name, pattern in RUNS.items():
        paths = glob.glob(pattern.format(k=fold))
        assert len(paths) == 1, (model_name, paths)
        frame = pd.read_csv(paths[0], sep="\t")
        frame["dir_id"] = frame["molecule_id"].str.slice(0, 4)
        predictions[model_name] = frame.set_index("molecule_id")[["rt", "pred_rt", "dir_id"]]
    id_sets = [set(frame.index) for frame in predictions.values()]
    assert all(ids == id_sets[0] for ids in id_sets), "runs differ in molecule_id sets"
    return predictions


def error_metrics(predicted, observed):
    """MAE, RMSE and bias = mean(predicted - observed), in the units of the inputs (s)."""
    error = np.asarray(predicted) - np.asarray(observed)
    return {"MAE": np.abs(error).mean(), "RMSE": np.sqrt((error**2).mean()), "bias": error.mean()}


def calibrate_system(system_rows, anchor_ids):
    """Fit the mapping on the anchors (in minutes) and calibrate the other rows (in seconds)."""
    is_anchor = system_rows.index.isin(anchor_ids)
    anchors, evaluation = system_rows[is_anchor], system_rows[~is_anchor]
    domain_minutes = system_rows["pred_rt"].to_numpy() / SECONDS_PER_MINUTE
    coefficients, info = fit_monotone_quadratic(
        anchors["pred_rt"] / SECONDS_PER_MINUTE, anchors["rt"] / SECONDS_PER_MINUTE, domain_minutes)
    calibrated = apply_mapping(coefficients, evaluation["pred_rt"].to_numpy() / SECONDS_PER_MINUTE)
    return {"calibrated": calibrated * SECONDS_PER_MINUTE, "info": info,
            "anchors": anchors, "evaluation": evaluation}


def mean_sd(values):
    return f"{np.mean(values):6.1f}±{np.std(values):5.1f}"


def save_fit_plot(plot_dir, model_name, strategy, system, rep, result, raw, calibrated):
    from experiments.two_step_calibration.plots import plot_calibration_fit
    info, anchors, evaluation = result["info"], result["anchors"], result["evaluation"]
    minutes = lambda series: series.to_numpy() / SECONDS_PER_MINUTE
    finite = info["finite"]
    plot_calibration_fit(
        Path(plot_dir) / f"{model_name}_{strategy}_{system}_rep{rep}",
        minutes(anchors["pred_rt"])[finite], minutes(anchors["rt"])[finite], info["kept"],
        minutes(evaluation["pred_rt"]), minutes(evaluation["rt"]),
        info["lad_coefficients"], info["ols_coefficients"], info["domain"], info["used"],
        [f"{system}, {model_name} ({strategy})", f"{len(anchors)} anchors",
         f"MAE {raw['MAE']:.0f} -> {calibrated['MAE']:.0f} s ({info['used']})"])


def evaluate_model(model_name, rows, strategy, args):
    system_summaries, skipped = [], []
    for system, system_rows in rows.groupby("dir_id", sort=True):
        if len(system_rows) < args.n_anchor + args.n_eval_min:
            skipped.append((system, len(system_rows)))
            continue
        raw_metrics, cal_metrics, used = [], [], []
        for rep in range(args.reps):
            anchor_ids = select_anchor_ids(
                system_rows.index.to_numpy(), args.n_anchor, f"cc|{args.fold}|{system}|{rep}",
                strategy, scores=system_rows["pred_rt"].to_numpy())
            result = calibrate_system(system_rows, anchor_ids)
            observed = result["evaluation"]["rt"].to_numpy()
            raw = error_metrics(result["evaluation"]["pred_rt"].to_numpy(), observed)
            calibrated = error_metrics(result["calibrated"], observed)
            raw_metrics.append(raw)
            cal_metrics.append(calibrated)
            used.append(result["info"]["used"])
            if args.plot_dir and (rep == 0 or result["info"]["used"] in ("lad(non_monotone)", "lad(negative)")):
                save_fit_plot(args.plot_dir, model_name, strategy, system, rep, result, raw, calibrated)
        system_summaries.append({
            "system": system, "n": len(system_rows), "n_eval": len(system_rows) - args.n_anchor,
            "raw": pd.DataFrame(raw_metrics), "cal": pd.DataFrame(cal_metrics),
            "used": " ".join(f"{k}={v}" for k, v in pd.Series(used).value_counts().items())})
    return system_summaries, skipped


def print_report(model_name, strategy, system_summaries, skipped, args):
    table = []
    for summary in system_summaries:
        row = {"system": summary["system"], "n": summary["n"], "n_eval": summary["n_eval"]}
        for kind in ("raw", "cal"):
            for metric in ("MAE", "RMSE", "bias"):
                row[f"{kind}_{metric}"] = mean_sd(summary[kind][metric])
        row["used"] = summary["used"]
        table.append(row)
    print(f"\n=== {model_name} | strategy={strategy} (fold {args.fold}, "
          f"n_anchor={args.n_anchor}, reps={args.reps}) ===")
    print(pd.DataFrame(table).to_string(index=False))
    print(f"skipped (too few rows): {skipped}")
    n_eval = np.array([s["n_eval"] for s in system_summaries])
    for kind, label in (("raw", "raw"), ("cal", "calibrated")):
        per_system = np.array([s[kind]["MAE"].mean() for s in system_summaries])
        per_rep = np.array([s[kind]["MAE"].to_numpy() for s in system_summaries])  # systems x reps
        weighted = (n_eval[:, None] * per_rep).sum(axis=0) / n_eval.sum()
        print(f"  {label:10s} systems-averaged MAE (unweighted mean over {len(per_system)} systems): "
              f"{per_system.mean():.1f} s | row-weighted MAE (sum n_eval*MAE / sum n_eval): "
              f"{weighted.mean():.1f} s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-anchor", type=int, default=15)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--n-eval-min", type=int, default=5)
    parser.add_argument("--anchor-strategy", choices=["random", "stratified", "both"], default="random")
    parser.add_argument("--plot-dir", default=None)
    args = parser.parse_args()
    if args.plot_dir:
        Path(args.plot_dir).mkdir(parents=True, exist_ok=True)

    predictions = load_fold_predictions(args.fold)
    strategies = ["random", "stratified"] if args.anchor_strategy == "both" else [args.anchor_strategy]
    for strategy in strategies:
        note = ("anchors shared across models" if strategy == "random"
                else "anchors are MODEL-SPECIFIC (bins of each model's predicted RT)")
        print(f"\n##### anchor strategy: {strategy} -- {note}")
        for model_name, rows in predictions.items():
            print_report(model_name, strategy, *evaluate_model(model_name, rows, strategy, args), args)


if __name__ == "__main__":
    main()
