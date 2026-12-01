"""Observation-weighted metrics shared by the evaluator and the aggregator."""

import numpy as np


def calculate_metrics(frame):
    error = (frame.pred_rt - frame.rt).abs()
    nonzero = frame.rt.ne(0)
    metrics = {
        "n_observations": int(len(frame)),
        "n_conditions": int(frame.cc_id.nunique()),
        "mae_s": float(error.mean()),
        "rmse_s": float(np.sqrt(error.pow(2).mean())),
        "mre_pct": float((error[nonzero] / frame.loc[nonzero, "rt"].abs() * 100).mean()) if nonzero.any() else None,
    }
    if "duration_seconds" in frame:
        available = frame.duration_seconds.notna()
        metrics["n_duration_observations"] = int(available.sum())
        metrics["n_duration_conditions"] = int(frame.loc[available, "cc_id"].nunique())
        metrics["mae_pct_duration"] = (
            float((100 * error[available] / frame.loc[available, "duration_seconds"]).mean())
            if available.any() else None
        )
    return metrics
