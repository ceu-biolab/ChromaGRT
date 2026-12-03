import numpy as np
import pytest

from src.benchmarks.two_step_calibration import apply_mapping, fit_monotone_quadratic, select_anchor_ids


def _slope(c, x):
    return c[1] + 2 * c[2] * x


def test_exact_quadratic_recovered():
    x = np.linspace(1, 20, 15)
    c_true = np.array([0.5, 1.2, 0.01])
    c, info = fit_monotone_quadratic(x, apply_mapping(c_true, x), x)
    np.testing.assert_allclose(c, c_true, atol=1e-6)
    assert info["n_anchor"] == 15


def test_single_outlier_ignored():
    x = np.linspace(1, 20, 15)
    c_true = np.array([0.5, 1.2, 0.01])
    y = apply_mapping(c_true, x)
    y[7] += 50.0
    c, info = fit_monotone_quadratic(x, y, x)
    np.testing.assert_allclose(c, c_true, atol=1e-4)
    assert info["n_ols"] < 15


def test_negative_shift_recovered():
    x = np.linspace(3, 25, 12)
    c, _ = fit_monotone_quadratic(x, x - 2.0, x)
    np.testing.assert_allclose(c, [-2.0, 1.0, 0.0], atol=1e-6)
    assert c[0] < 0


def test_concave_increasing_accepted():
    x = np.linspace(1, 20, 15)
    c, info = fit_monotone_quadratic(x, 1 + 2 * x - 0.04 * x**2, x)
    assert c[2] < 0
    np.testing.assert_allclose(c, [1.0, 2.0, -0.04], atol=1e-6)
    assert info["used"] == "ols"


def test_non_monotone_data_gives_monotone_mapping():
    x = np.linspace(1, 20, 20)
    y = 10 - 0.1 * (x - 10) ** 2 + 5  # increasing then decreasing
    c, info = fit_monotone_quadratic(x, y, x)
    assert _slope(c, 1) >= -1e-9 and _slope(c, 20) >= -1e-9
    assert info["used"] in {"ols", "lad(ols_failed)", "lad(non_monotone)", "lad(negative)"}


def test_non_finite_anchors_ignored():
    x = np.linspace(1, 20, 12)
    y = 2 * x + 1
    x2 = np.r_[x, np.nan, 5.0]
    y2 = np.r_[y, 3.0, np.inf]
    c, info = fit_monotone_quadratic(x2, y2, x)
    assert info["n_anchor"] == 12
    np.testing.assert_allclose(c, [1.0, 2.0, 0.0], atol=1e-6)


def test_info_exposes_fit_details():
    x = np.linspace(1, 20, 20)
    y = 10 - 0.1 * (x - 10) ** 2 + 5  # increasing then decreasing
    x_all, y_all = np.r_[x, np.nan], np.r_[y, 1.0]
    c, info = fit_monotone_quadratic(x_all, y_all, x)
    assert info["finite"].shape == (21,) and info["finite"].sum() == 20
    assert info["kept"].shape == (20,) and info["kept"].sum() == info["n_ols"]
    assert info["domain"] == (1.0, 20.0)
    assert info["used"] == "lad(non_monotone)"
    np.testing.assert_array_equal(c, info["lad_coefficients"])
    lo, hi = info["domain"]
    assert not (_slope(info["ols_coefficients"], lo) >= 0 and _slope(info["ols_coefficients"], hi) >= 0)


IDS = np.array([f"0390_{i:03d}" for i in range(40)])
SCORES = np.random.default_rng(0).uniform(1, 20, 40)


@pytest.mark.parametrize("strategy", ["random", "stratified"])
def test_anchor_selection_ignores_input_order_and_is_deterministic(strategy):
    perm = np.random.default_rng(1).permutation(40)
    first = select_anchor_ids(IDS, 8, "cc|0|0390|3", strategy, SCORES)
    shuffled = select_anchor_ids(IDS[perm], 8, "cc|0|0390|3", strategy, SCORES[perm])
    again = select_anchor_ids(IDS, 8, "cc|0|0390|3", strategy, SCORES)
    np.testing.assert_array_equal(first, shuffled)
    np.testing.assert_array_equal(first, again)
    assert len(set(first)) == 8


def test_stratified_picks_one_id_per_equal_width_bin():
    chosen = select_anchor_ids(IDS, 8, "k", "stratified", SCORES)
    edges = np.linspace(SCORES.min(), SCORES.max(), 9)
    bins = np.clip(np.searchsorted(edges, SCORES, side="right") - 1, 0, 7)
    chosen_bins = bins[np.isin(IDS, chosen)]
    for b in range(8):
        if (bins == b).any():
            assert (chosen_bins == b).sum() >= 1  # every populated bin is represented
    assert len(set(chosen)) == 8


def test_stratified_fills_empty_bins_with_nearest_free_id():
    ids = np.array([f"x{i}" for i in range(6)])
    rt = np.array([0.0, 0.1, 0.2, 0.3, 9.9, 10.0])  # middle of the run is empty
    chosen = set(select_anchor_ids(ids, 4, "k", "stratified", rt))
    assert len(chosen) == 4 and {"x4", "x5"} <= chosen  # both late compounds are needed


def test_anchor_selection_errors():
    with pytest.raises(ValueError):
        select_anchor_ids(IDS, 41, "k")
    with pytest.raises(ValueError):
        select_anchor_ids(IDS, 5, "k", "stratified")


def test_mapping_never_negative_on_domain():
    # A steep linear relation crossing zero inside the domain: y = 3x - 6 on [0.5, 10].
    x = np.linspace(0.5, 10, 20)
    c, info = fit_monotone_quadratic(x, 3 * x - 6, x)
    grid = np.linspace(0.5, 10, 200)
    assert apply_mapping(c, grid).min() >= -1e-9
    assert _slope(c, 0.5) >= -1e-9 and _slope(c, 10) >= -1e-9
    assert info["used"] in {"lad(negative)", "lad(ols_failed)"}
