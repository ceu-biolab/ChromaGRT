"""Scenario-aware Graphormer-RT loading without changing the shared CC audit code."""
import json

import pandas as pd

KEY_COLUMNS = ["cc_id", "molecule_id", "inchi.std"]
SPLIT_FILES = {"train": "train_data.tsv", "valid": "val_data.tsv", "test": "test_data.tsv"}


def read_manifest(path, scenario, n_folds=10):
    """Validate observation assignments; BM's -1 rows always belong to training."""
    manifest = pd.read_csv(path, sep="\t", dtype=dict.fromkeys(KEY_COLUMNS, str))
    if manifest[[*KEY_COLUMNS, "base_fold"]].isna().any().any() or manifest.duplicated(KEY_COLUMNS).any():
        raise ValueError(f"Missing assignments or non-unique observation keys in {path}")
    folds = set(range(n_folds))
    allowed = folds | ({-1} if scenario == "bm_scaffold" else set())
    if not manifest.base_fold.isin(allowed).all() or not folds.issubset(set(manifest.base_fold)):
        raise ValueError(f"Invalid {scenario} fold assignments in {path}")
    if scenario == "cc" and manifest.groupby("cc_id").base_fold.nunique().ne(1).any():
        raise ValueError(f"Conditions spanning multiple base folds in {path}")
    manifest["base_fold"] = manifest.base_fold.astype(int)
    return manifest


def validate_split(table, manifest, fold, split, n_folds=10):
    """Check exact split membership, retaining training-only rows in every fold."""
    inner = (fold + 1) % n_folds
    expected = {
        "train": ~manifest.base_fold.isin((fold, inner)),
        "valid": manifest.base_fold.eq(inner),
        "test": manifest.base_fold.eq(fold),
    }[split]
    actual_keys = pd.MultiIndex.from_frame(table[KEY_COLUMNS])
    expected_keys = pd.MultiIndex.from_frame(manifest.loc[expected, KEY_COLUMNS])
    if (set(table.split) != {split} or not actual_keys.is_unique
            or len(actual_keys) != len(expected_keys) or not actual_keys.isin(expected_keys).all()):
        raise ValueError(f"Rows in fold {fold} {split} do not match the scenario manifest")


def load_predictions(scenario, root, asset_dir, manifest_path, n_folds=10):
    """Join exports to verified split rows, reusing the shared Graphormer-RT checks.

    Kept from experiments.cc_ablations.load_reference: split membership against the manifest,
    Graphormer-RT manifest integrity, evaluation metadata, the prediction join and target check
    (_read_predictions) and the checkpoint seed. Left out, as they are not calibration inputs:
    the raw-imputation audits of the ChromaGRT feature columns (validate_split in
    experiments.cc_ablations.data), column novelty (column_status) and resource summaries.
    """
    from experiments.cc_ablations.graphormer_reference import _checkpoint_info, _read_predictions

    manifest = read_manifest(manifest_path, scenario, n_folds)
    frames, seeds = [], set()
    for fold in range(n_folds):
        manifest_name = f"fold_{fold}_graphormer_rt_manifest.csv"
        graph_manifest = pd.read_csv(asset_dir / "graphormer_rt_manifests" / manifest_name,
                                     dtype={"method_id": str})
        if (graph_manifest.sample_id.duplicated().any() or graph_manifest.row_index.duplicated().any()
                or set(graph_manifest.split) != set(SPLIT_FILES)):
            raise ValueError(f"Malformed Graphormer-RT manifest {manifest_name}")
        fold_dir = root / f"fold_{fold}"
        for split, filename in SPLIT_FILES.items():
            table = pd.read_csv(
                asset_dir / "chromagrt_splits" / f"fold_{fold}" / filename, sep="\t",
                usecols=[*KEY_COLUMNS, "split", "sample_id", "row_index", "graphormer_rt_method_id",
                         "smiles.std", "rt"],
                dtype=dict.fromkeys([*KEY_COLUMNS, "graphormer_rt_method_id"], str),
            )
            validate_split(table, manifest, fold, split, n_folds)
            path = None
            if split != "train":
                eval_dir = fold_dir / f"eval_{split}"
                metadata = json.loads((eval_dir / "metrics.json").read_text())
                if not metadata["manifest"].endswith("/" + manifest_name) or metadata["split"] != split:
                    raise ValueError(f"Invalid Graphormer-RT evaluation metadata in {eval_dir}")
                path = eval_dir / "predictions.csv"
            paired = _read_predictions(path, table, graph_manifest, split, fold)
            if split == "test":
                seed = int(metadata.get("seed", 23))
                _checkpoint_info(fold_dir / "checkpoint_last.pt", fold, seed)
                seeds.add(seed)
                frames.append(paired.assign(fold=fold))
    if len(seeds) != 1:
        raise ValueError("Graphormer-RT reference mixes model seeds")
    return pd.concat(frames, ignore_index=True)
