"""Join a Graphormer-RT CC run to the exact published benchmark observations."""

from argparse import Namespace
import json

import numpy as np
import pandas as pd
import torch

from experiments.cc_ablations.data import column_status, read_split, validate_fold


def _read_predictions(path, split_table, graph_manifest, graph_split, fold):
    expected = split_table.merge(
        graph_manifest.loc[graph_manifest.split.eq(graph_split), ["sample_id", "row_index", "method_id", "smiles", "rt"]],
        on="sample_id", suffixes=("", "_graph"), validate="one_to_one",
    )
    if len(expected) != len(split_table) or len(expected) != graph_manifest.split.eq(graph_split).sum():
        raise ValueError(f"Graphormer-RT manifest coverage differs in fold {fold} {graph_split}")
    if (
        not expected.row_index.eq(expected.row_index_graph).all()
        or not expected.graphormer_rt_method_id.eq(expected.method_id).all()
        or not np.allclose(expected.rt, expected.rt_graph * 60, rtol=0, atol=0.002)
        or not expected.smiles.str.replace("Q", "#").eq(expected["smiles.std"]).all()
    ):
        raise ValueError(f"Graphormer-RT manifest row, method, target or SMILES differ in fold {fold} {graph_split}")
    if path is None:
        return None

    predictions = pd.read_csv(path, dtype={"Method": str}).rename(columns={
        "Method": "method_id", "SMILES": "smiles", "True RT": "rt_graph_export",
        "Predicted RT": "pred_rt",
    })
    expected["smiles"] = expected.smiles.str.replace("Q", "#")
    paired = expected.merge(
        predictions[["method_id", "smiles", "rt_graph_export", "pred_rt"]],
        on=["method_id", "smiles"], how="outer", validate="one_to_one", indicator=True,
    )
    if (
        not paired["_merge"].eq("both").all()
        or not np.isfinite(paired.pred_rt).all()
        or not np.allclose(paired.rt, paired.rt_graph_export, rtol=0, atol=0.002)
    ):
        raise ValueError(f"Graphormer-RT predictions do not match fold {fold} {graph_split}")
    return paired


def _checkpoint_info(path, fold, seed):
    if not path.is_file():
        return {"fold": fold, "seed": seed, "checkpoint_verified": False}
    with torch.serialization.safe_globals([Namespace]):
        checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    config = checkpoint["cfg"]
    if int(config["common"]["seed"]) != seed:
        raise ValueError(f"Graphormer-RT checkpoint seed differs from evaluation metadata: {path}")
    return {
        "fold": fold,
        "seed": seed,
        "checkpoint_verified": True,
        "max_epochs": config["optimization"]["max_epoch"],
        "early_stopping_patience": config["checkpoint"]["patience"],
        "validation_monitor": config["checkpoint"]["best_checkpoint_metric"],
        "objective": config["criterion"]["_name"],
        "trainable_parameters": sum(tensor.numel() for tensor in checkpoint["model"].values()),
        "training_seconds": checkpoint["extra_state"]["previous_training_time"],
    }


def load_reference(root, asset_dir, manifest, raw, durations=None):
    frames = []
    resources = []
    identities = raw["column_identity"]
    for fold in sorted(manifest.base_fold.unique()):
        validate_fold(asset_dir, manifest, fold, raw)
        fold_dir = root / f"fold_{fold}"
        manifest_name = f"fold_{fold}_graphormer_rt_manifest.csv"
        graph_manifest = pd.read_csv(asset_dir / "graphormer_rt_manifests" / manifest_name, dtype={"method_id": str})
        if (
            graph_manifest.sample_id.duplicated().any() or graph_manifest.row_index.duplicated().any()
            or set(graph_manifest.split) != {"train", "valid", "test"}
        ):
            raise ValueError(f"Malformed Graphormer-RT manifest {manifest_name}")

        for split in ("train", "valid", "test"):
            path = None
            if split != "train":
                eval_dir = fold_dir / f"eval_{split}"
                metadata = json.loads((eval_dir / "metrics.json").read_text())
                if not metadata["manifest"].endswith("/" + manifest_name) or metadata["split"] != split:
                    raise ValueError(f"Invalid Graphormer-RT evaluation metadata in {eval_dir}")
                path = eval_dir / "predictions.csv"
            table = read_split(
                asset_dir, fold, split,
                usecols=["sample_id", "row_index", "graphormer_rt_method_id", "cc_id", "molecule_id", "inchi.std", "smiles.std", "rt"],
                converters={"graphormer_rt_method_id": str},
            )
            paired = _read_predictions(path, table, graph_manifest, split, fold)
            if split == "train":
                vocabulary = identities.reindex(table.cc_id.unique()).dropna().unique()
            if split == "test":
                paired["fold"] = int(fold)
                paired["seed"] = int(metadata.get("seed", 23))
                resources.append(_checkpoint_info(fold_dir / "checkpoint_last.pt", fold, int(paired.seed.iloc[0])))
                paired["column_status"] = column_status(paired, identities, vocabulary)
                if durations is not None:
                    paired["duration_seconds"] = paired.cc_id.map(durations)
                frames.append(paired)
    if len({int(frame.seed.iloc[0]) for frame in frames}) != 1:
        raise ValueError("Graphormer-RT reference mixes model seeds")
    return pd.concat(frames, ignore_index=True), pd.DataFrame(resources)
