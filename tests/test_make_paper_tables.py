import pandas as pd
import pytest

import numpy as np

from experiments.two_step_calibration import make_paper_tables as tables
from experiments.two_step_calibration.run_post0392_calibration import post0392_anchor_ids


def _fold_draws(rmse_by_draw):
    """Equal-weight folds; rmse_by_draw[draw] = fold RMSEs."""
    records = [{"fold": fold, "rep": rep, "n_k": 1.0, **{m: 0.0 for m in tables.METRICS}, "RMSE": value}
               for rep, values in enumerate(rmse_by_draw) for fold, value in enumerate(values)]
    return pd.DataFrame(records)


def test_rmse_is_aggregated_per_draw_then_averaged():
    summary = tables.aggregate(_fold_draws([(0.0, 10.0), (10.0, 0.0)]))
    assert summary["RMSE"][0] == pytest.approx(50 ** 0.5)  # not 5.0 (average over draws first)


def test_fold_mae_is_averaged_over_draws():
    frame = _fold_draws([(0.0, 10.0), (10.0, 0.0)])
    frame["MAE"] = frame["RMSE"]
    assert tables.aggregate(frame)["MAE_by_fold"].tolist() == [5.0, 5.0]


def test_validate_inputs_names_missing_strategy():
    reps_ok = pd.DataFrame([{"model": model, "strategy": "random", "n_anchor": n, "rep": 0}
                            for model in tables.MODEL_ORDER for n in (15, tables.LARGE_N)])
    with pytest.raises(ValueError, match="stratified"):
        tables.validate_inputs(reps_ok, tables.Setup(1, 5), [15], 15)


def test_aggregate_checkpoints_uses_sample_sd_equal_weights_and_averages_draws():
    frame = _fold_draws([(0.0, 10.0, 20.0), (10.0, 10.0, 10.0)])
    frame["n_k"] = [1.0, 5.0, 100.0] * 2  # weights must be ignored
    frame["MAE"] = frame["RMSE"]
    summary = tables.aggregate_checkpoints(frame)
    assert summary["RMSE"][0] == pytest.approx((10.0 + 10.0) / 2)  # plain mean, not root mean square
    assert summary["RMSE"][1] == pytest.approx((10.0 + 0.0) / 2)  # ddof=1 SD per draw, then mean
    assert summary["n_folds"] == 3
    assert summary["MAE_by_fold"].tolist() == [5.0, 10.0, 15.0]


def test_post0392_anchors_depend_only_on_system_dir_and_draw():
    import pandas as pd
    ids = [f"0394_{i:05d}" for i in range(40)]
    rows = pd.DataFrame({"rt": np.linspace(1, 100, 40)}, index=ids)
    first = post0392_anchor_ids(rows, "0394", 3, 15, "random")
    assert set(first) == set(post0392_anchor_ids(rows.iloc[::-1], "0394", 3, 15, "random"))
    assert set(first) != set(post0392_anchor_ids(rows, "0394", 4, 15, "random"))


def test_seen_condition_table_is_skipped_when_results_are_missing(tmp_path):
    assert tables.seen_condition_table(tmp_path, "random", 15) is None


def test_seen_condition_table_rejects_results_of_another_scenario(tmp_path, monkeypatch):
    (tmp_path / "random").mkdir()
    monkeypatch.setattr(tables, "load_results", lambda _: (None, None, {"scenario": "cc"}))
    with pytest.raises(ValueError, match="'cc', not 'random'"):
        tables.seen_condition_table(tmp_path, "random", 15)
