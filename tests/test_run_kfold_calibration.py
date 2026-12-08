import numpy as np
import pandas as pd

from experiments.two_step_calibration import run_kfold_calibration as kfold
from src.benchmarks.two_step_calibration import select_anchor_ids


def _system(n=40):
    ids = [f"0002_{i:06d}" for i in range(n)]
    return pd.DataFrame({"rt": np.linspace(60, 600, n)}, index=ids)


def test_cc_anchors_keep_the_original_seed_key():
    rows = _system()
    for strategy in ("random", "stratified"):
        expected = select_anchor_ids(rows.index.to_numpy(), 15, "cc|3|0002|7", strategy,
                                     observed_rt=rows["rt"].to_numpy())
        actual = kfold.kfold_anchor_ids("cc", 3, rows, "0002", 7, 15, strategy)
        assert list(actual) == list(expected)


def test_scenarios_draw_different_anchors():
    rows = _system()
    draws = {s: tuple(kfold.kfold_anchor_ids(s, 3, rows, "0002", 7, 15, "random")) for s in kfold.SCENARIOS}
    assert len(set(draws.values())) == len(kfold.SCENARIOS)


def test_all_scenarios_is_the_default():
    assert kfold.parse_args([]).scenario == "all"
    assert kfold.parse_args(["--scenario", "random"]).scenario == "random"
