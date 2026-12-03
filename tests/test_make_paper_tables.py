import pandas as pd
import pytest

from experiments.two_step_calibration import make_paper_tables as tables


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
