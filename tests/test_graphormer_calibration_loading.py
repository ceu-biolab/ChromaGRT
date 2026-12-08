import json

import numpy as np
import pandas as pd
import pytest

from experiments.two_step_calibration import graphormer_predictions as graph
from experiments.two_step_calibration import run_kfold_calibration as kfold


def _manifest(scenario):
    folds = list(range(10)) + ([-1] if scenario == "bm_scaffold" else [])
    return pd.DataFrame({
        "cc_id": [f"cc_{i}" if scenario == "cc" else "cc_0" for i in range(len(folds))],
        "molecule_id": [f"0002_{i:06d}" for i in range(len(folds))],
        "inchi.std": [f"inchi_{i}" for i in range(len(folds))],
        "base_fold": folds,
    })


@pytest.mark.parametrize("scenario", kfold.SCENARIOS)
def test_scenario_manifest_accepts_the_expected_assignments(tmp_path, scenario):
    expected = _manifest(scenario)
    path = tmp_path / "manifest.tsv"
    expected.to_csv(path, sep="\t", index=False)
    pd.testing.assert_frame_equal(graph.read_manifest(path, scenario), expected)


@pytest.mark.parametrize("scenario", ["cc", "random"])
def test_training_only_assignment_is_rejected_outside_bm(tmp_path, scenario):
    path = tmp_path / "manifest.tsv"
    _manifest("bm_scaffold").to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="Invalid .* fold assignments"):
        graph.read_manifest(path, scenario)


@pytest.mark.parametrize("corruption", ["missing_fold", "fractional_fold", "duplicate_key", "missing_key", "split_condition"])
def test_manifest_rejects_invalid_assignments(tmp_path, corruption):
    manifest = _manifest("cc")
    if corruption == "missing_fold":
        manifest = manifest.iloc[:-1]
    elif corruption == "fractional_fold":
        manifest["base_fold"] = manifest.base_fold.astype(float)
        manifest.loc[0, "base_fold"] = 0.5
    elif corruption == "duplicate_key":
        manifest = pd.concat([manifest, manifest.iloc[:1]], ignore_index=True)
    elif corruption == "missing_key":
        manifest.loc[0, "molecule_id"] = None
    else:
        manifest.loc[0, "cc_id"] = manifest.loc[1, "cc_id"]
    path = tmp_path / "manifest.tsv"
    manifest.to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError):
        graph.read_manifest(path, "cc")


def test_bm_fold_nine_wraps_to_zero_and_keeps_training_only_rows():
    manifest = _manifest("bm_scaffold")
    train = manifest.loc[manifest.base_fold.isin([-1, *range(1, 9)])].assign(split="train")
    valid = manifest.loc[manifest.base_fold.eq(0)].assign(split="valid")
    test = manifest.loc[manifest.base_fold.eq(9)].assign(split="test")
    for split, table in [("train", train), ("valid", valid), ("test", test)]:
        graph.validate_split(table, manifest, 9, split)
    with pytest.raises(ValueError, match="fold 9 train"):
        graph.validate_split(train.loc[train.base_fold.ne(-1)], manifest, 9, "train")
    with pytest.raises(ValueError, match="fold 9 train"):
        graph.validate_split(pd.concat([train, valid.assign(split="train")]), manifest, 9, "train")
    with pytest.raises(ValueError, match="fold 9 valid"):
        graph.validate_split(valid.iloc[:0], manifest, 9, "valid")


def _write_exports(tmp_path, scenario):
    manifest = _manifest(scenario)
    manifest_path = tmp_path / "manifest.tsv"
    manifest.to_csv(manifest_path, sep="\t", index=False)
    assets = tmp_path / "benchmarks" / "article-v1" / scenario
    graph_dir = assets / "graphormer_rt_manifests"
    graph_dir.mkdir(parents=True)
    run = tmp_path / "run"
    rows = manifest.assign(
        sample_id=np.arange(len(manifest)), row_index=np.arange(len(manifest)),
        graphormer_rt_method_id="0002", rt=60.0 * (np.arange(len(manifest)) + 1),
        **{"smiles.std": ["C" * (i + 1) for i in range(len(manifest))]},
    )
    for fold in range(10):
        inner = (fold + 1) % 10
        selections = {"train": ~rows.base_fold.isin((fold, inner)),
                      "valid": rows.base_fold.eq(inner), "test": rows.base_fold.eq(fold)}
        tables = []
        split_dir = assets / "chromagrt_splits" / f"fold_{fold}"
        split_dir.mkdir(parents=True)
        name = f"fold_{fold}_graphormer_rt_manifest.csv"
        for split, selection in selections.items():
            table = rows.loc[selection].assign(split=split)
            table.to_csv(split_dir / graph.SPLIT_FILES[split], sep="\t", index=False)
            tables.append(table.rename(columns={"graphormer_rt_method_id": "method_id",
                                                "smiles.std": "smiles"}).assign(rt=table.rt / 60))
            if split != "train":
                eval_dir = run / f"fold_{fold}" / f"eval_{split}"
                eval_dir.mkdir(parents=True)
                (eval_dir / "metrics.json").write_text(json.dumps({
                    "manifest": f"/assets/{name}", "split": split, "seed": 23,
                }))
                pd.DataFrame({"Method": table.graphormer_rt_method_id, "SMILES": table["smiles.std"],
                              "True RT": table.rt, "Predicted RT": table.rt + 6}).to_csv(
                    eval_dir / "predictions.csv", index=False)
        pd.concat(tables).to_csv(graph_dir / name, index=False)
    return manifest_path, assets, run


@pytest.fixture
def exports(tmp_path, monkeypatch, request):
    pytest.importorskip("torch")  # The shared export-join module imports the training stack.
    scenario = request.param
    manifest_path, assets, run = _write_exports(tmp_path, scenario)
    monkeypatch.setitem(kfold.SCENARIOS, scenario, {
        **kfold.SCENARIOS[scenario], "manifest": manifest_path, "graphormer_run": str(run),
    })
    return scenario, assets


@pytest.mark.parametrize("exports", ["random", "bm_scaffold"], indirect=True)
def test_fresh_cache_rebuild_and_reload(exports, tmp_path, monkeypatch):
    scenario, _ = exports
    cache_path = kfold.graphormer_cache_path(scenario, tmp_path / "cache")
    first, _ = kfold.load_graphormer_predictions(scenario, tmp_path, cache_path)
    assert list(first.columns) == kfold.GRAPHORMER_CACHE_COLUMNS
    assert sorted(first.fold.unique()) == list(range(10))
    assert len(first) == 10
    assert first.molecule_id.is_unique
    assert set(first.molecule_id) == set(_manifest(scenario).loc[lambda m: m.base_fold.ge(0), "molecule_id"])
    np.testing.assert_array_equal(first.pred_rt - first.rt, 6)
    rebuilt, _ = kfold.load_graphormer_predictions(scenario, tmp_path, cache_path, rebuild=True)
    pd.testing.assert_frame_equal(first, rebuilt)

    def unexpected_rebuild(*args, **kwargs):
        pytest.fail("A valid cache must not rebuild predictions")

    monkeypatch.setattr(kfold, "build_graphormer_predictions", unexpected_rebuild)
    cached, _ = kfold.load_graphormer_predictions(scenario, tmp_path, cache_path)
    pd.testing.assert_frame_equal(first, cached)


@pytest.mark.parametrize("exports", ["bm_scaffold"], indirect=True)
def test_loader_rejects_missing_training_only_rows(exports, tmp_path):
    scenario, assets = exports
    path = assets / "chromagrt_splits" / "fold_9" / "train_data.tsv"
    table = pd.read_csv(path, sep="\t")
    table.loc[table.base_fold.ne(-1)].to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="fold 9 train"):
        kfold.build_graphormer_predictions(scenario, tmp_path)


@pytest.mark.parametrize("exports", ["random"], indirect=True)
def test_loader_rejects_prediction_target_mismatch(exports, tmp_path):
    scenario, _ = exports
    path = tmp_path / "run" / "fold_0" / "eval_test" / "predictions.csv"
    predictions = pd.read_csv(path)
    predictions["True RT"] += 1
    predictions.to_csv(path, index=False)
    with pytest.raises(ValueError, match="predictions do not match fold 0 test"):
        kfold.build_graphormer_predictions(scenario, tmp_path)
