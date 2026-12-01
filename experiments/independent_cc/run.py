"""Fit on original CC fold 0, then infer and compare on the frozen external cohort."""
import argparse
from itertools import combinations
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import torch

from experiments.cc_ablations.compatibility import compatible_protocol
from experiments.cc_ablations.data import digest_file
from experiments.cc_ablations.metrics import calculate_metrics
from experiments.cc_ablations.run import write_json
from experiments.independent_cc.prepare import tsv
from experiments.cc_ablations.matrix import model_config
from src.training.model_backends.chromagrt_backend import load_chromagrt_predictor, predict_chromagrt
from src.training.model_backends.chromagrt_model import ChromaGRTRegressor

CHROMA = ("standard", "condition_shift")
MODELS = (*CHROMA, "graphormer_rt")


def freeze(assets, results, graph_env):
    protocol_path = assets / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    for name, expected in protocol["artifacts_sha256"].items():
        if digest_file(assets / name) != expected:
            raise ValueError(f"Frozen artifact changed: {name}")
    for name in ("train", "valid", "original_descriptors"):
        entry = protocol["files"][name]
        if digest_file(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"Original fit input changed: {name}")
    receipt = results / "protocol.json"
    settings = {
        "assets_protocol_sha256": digest_file(protocol_path), "graph_env": graph_env,
        "fold": 0, "chromagrt_seed": 42, "graphormer_seed": 23,
        "chromagrt": {"variants": list(CHROMA), "max_epochs": 250, "early_stopping_patience": 30, "monitor": "val_mae"},
        "graphormer": {"max_epochs": 250, "patience_after_warmup": 30, "criterion": "mse_rt", "lr": 1e-4, "ffn": 512},
        "launchers_sha256": {str(path): digest_file(path) for path in (
            Path(__file__),
            Path("experiments/cc_ablations/run.py"),
            Path("src/benchmarks/graphormer_rt/scripts/run_graphormer_rt.sh"),
            Path("src/benchmarks/graphormer_rt/evaluate_report_rp.py"),
        )},
    }
    if receipt.exists():
        if json.loads(receipt.read_text()) != settings:
            raise ValueError("Evaluation protocol changed")
    else:
        results.mkdir(parents=True, exist_ok=True)
        if any(results.iterdir()):
            raise ValueError("Choose a fresh results directory for this protocol")
        write_json(receipt, settings)
    return protocol


def graph_env_for(assets, results, fit):
    return {
        **os.environ,
        "GRAPHORMER_RT_DATA_DIR": str(assets),
        "GRAPHORMER_RT_RP_CSV": str(assets / ("graph_fit.csv" if fit else "report_rp.csv")),
        "GRAPHORMER_RT_RP_METADATA": str(assets / ("graph_fit_metadata.pickle" if fit else "RP_metadata.pickle")),
        "GRAPHORMER_RT_MANIFEST": str(assets / ("graph_fit_manifest.csv" if fit else "graph_manifest.csv")),
        "GRAPHORMER_RT_SAVE_DIR": str(results / "graphormer_rt"),
        "GRAPHORMER_RT_ALLOW_MANIFEST_SUBSET": "0",
        "GRAPHORMER_RT_SHUFFLE_TRAIN_MANIFEST": "1",
        "GRAPHORMER_RT_SEED": "23",
        "GRAPHORMER_RT_SPLIT_SEED": "23",
        "GRAPHORMER_RT_EVAL_AFTER_TRAIN": "0",
        "GRAPHORMER_RT_CRITERION": "mse_rt",
        "GRAPHORMER_RT_LR": "0.0001",
        "GRAPHORMER_RT_MAX_EPOCH": "250",
        "GRAPHORMER_RT_PATIENCE": "30",
        "GRAPHORMER_RT_ENCODER_FFN_EMBED_DIM": "512",
        "GRAPHORMER_RT_ENCODER_EMBED_DIM": "512",
        "GRAPHORMER_RT_ENCODER_LAYERS": "8",
        "GRAPHORMER_RT_ENCODER_ATTENTION_HEADS": "64",
        "GRAPHORMER_RT_MLP_LAYERS": "5",
    }


def fit_models(args, protocol, models):
    original_train = Path(protocol["files"]["train"]["path"])
    article = original_train.parents[5]
    chroma = [model for model in models if model in CHROMA]
    if chroma:
        subprocess.run([
            sys.executable, "-m", "experiments.cc_ablations.run", "--phase", "fit", "--folds", "0",
            "--seeds", "42", "--data-root", str(article), "--asset-dir", str(original_train.parents[2]),
            "--results", str(args.results / "chromagrt"), "--variants", *chroma,
        ], check=True)
        for model in chroma:
            root = args.results / "chromagrt" / model / "seed_42/fold_0"
            fit = json.loads((root / "fit.json").read_text())
            write_json(root / "independent_fit.json", {
                name: digest_file(root / name) for name in ("fit.json", "preprocessing.joblib", fit["best_checkpoint"])
            })
    if "graphormer_rt" in models:
        graph_done = args.results / "graphormer_fit.json"
        if not graph_done.exists():
            subprocess.run([args.conda, "run", "--no-capture-output", "-n", args.graph_env, "bash",
                            "src/benchmarks/graphormer_rt/scripts/run_graphormer_rt.sh"],
                           env=graph_env_for(args.assets, args.results, True), check=True)
            path = args.results / "graphormer_rt/checkpoint_best.pt"
            write_json(graph_done, {"checkpoint_sha256": digest_file(path)})


def validate_chroma_fit(root, model, protocol):
    fit = json.loads((root / "fit.json").read_text())
    job = json.loads((root / "run.json").read_text())
    for split in ("train", "valid"):
        if job["splits"][split]["sha256"] != protocol["files"][split]["sha256"]:
            raise ValueError(f"Unexpected ChromaGRT fit split for {model}")
    config = fit["model"]
    expected = json.loads(json.dumps(model_config(model, 42, job["model"]["accelerator"], 250, 0)))
    if (job["variant"] != model or job["fold"] != 0 or job["metadata"] != "full"
        or job["condition_path"] != "both" or any(config.get(key) != value for key, value in expected.items())
        or job["protocol"]["smoke_rows_per_condition"] is not None
        or job["protocol"]["sha256"]["descriptors"] != protocol["files"]["original_descriptors"]["sha256"]):
        raise ValueError(f"Unexpected ChromaGRT configuration for {model}")
    return fit, job


def reuse_checkpoints(args, protocol):
    graph = args.graph_checkpoint.resolve()
    with torch.serialization.safe_globals([argparse.Namespace]):
        state = torch.load(graph, map_location="cpu", mmap=True, weights_only=True)
    config = state["cfg"]
    graph_model = config["model"]
    if isinstance(graph_model, argparse.Namespace):
        graph_model = vars(graph_model)
    expected_model = {"encoder_layers": 8, "encoder_embed_dim": 512, "encoder_ffn_embed_dim": 512,
                      "encoder_attention_heads": 64, "mlp_layers": 5}
    if (config["common"]["seed"] != 23 or config["criterion"]["_name"] != "mse_rt"
        or config["optimization"]["max_epoch"] != 250
        or config["task"]["pretrained_model_name"] != "none"
        or config["checkpoint"]["patience"] != 30
        or any(graph_model.get(key) != value for key, value in expected_model.items())):
        raise ValueError("Historical Graphormer-RT configuration differs from the protocol")

    copies = {}
    for model in CHROMA:
        relative = Path(model) / "seed_42/fold_0"
        source = args.chroma_checkpoints.resolve() / relative
        fit, job = validate_chroma_fit(source, model, protocol)
        implementation = compatible_protocol(model, job["protocol"])["implementation"]
        if any(digest_file(Path(path)) != value for path, value in implementation.items()):
            raise ValueError(f"Unverified historical ChromaGRT implementation for {model}")
        names = ("fit.json", "run.json", "preprocessing.joblib", fit["best_checkpoint"])
        target = args.results / "chromagrt" / relative
        copies.update({target / name: source / name for name in names})
    copies[args.results / "graphormer_rt/checkpoint_best.pt"] = graph

    hashes = {dest: digest_file(source) for dest, source in copies.items()}
    for dest, expected in hashes.items():
        if dest.exists() and digest_file(dest) != expected:
            raise ValueError(f"Existing result conflicts with checkpoint registration: {dest}")
    for dest, source in copies.items():
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_suffix(".copying")
            shutil.copyfile(source, temp)
            if digest_file(temp) != hashes[dest]:
                raise ValueError(f"Source changed while copying: {source}")
            temp.replace(dest)
    for model in CHROMA:
        target = args.results / "chromagrt" / model / "seed_42/fold_0"
        write_json(target / "independent_fit.json", {dest.name: value for dest, value in hashes.items() if dest.parent == target})
    write_json(args.results / "graphormer_fit.json", {
        "checkpoint_sha256": hashes[args.results / "graphormer_rt/checkpoint_best.pt"],
        "training_provenance": "User confirmed original CC fold 0 train/validation and preprocessing",
    })
    write_json(args.results / "reused_checkpoints.json", {
        str(dest.relative_to(args.results)): {"source": str(source), "sha256": hashes[dest]}
        for dest, source in copies.items()
    })


def chroma_predictions(model, test, args, protocol):
    root = args.results / "chromagrt" / model / "seed_42/fold_0"
    fit, _ = validate_chroma_fit(root, model, protocol)
    receipt = json.loads((root / "independent_fit.json").read_text())
    for name in ("fit.json", "preprocessing.joblib", fit["best_checkpoint"]):
        if receipt.get(name) != digest_file(root / name):
            raise ValueError(f"Unregistered ChromaGRT artifact: {model}/{name}")
    processor, target = joblib.load(root / "preprocessing.joblib")
    processor.descriptor_path = args.assets / "test_descriptors.tsv"
    # The original normalizer expects all and only the original columns in order.
    original = tsv(Path(protocol["files"]["train"]["path"]), nrows=0).columns
    input_frame = test.reindex(columns=original).copy()
    input_frame["split"] = "test"
    processed = processor.transform(input_frame, None)
    predictor = load_chromagrt_predictor(root / fit["best_checkpoint"], processor.condition_columns,
                                         target, fit["model"], ChromaGRTRegressor)
    return predict_chromagrt(predictor, processed).reshape(-1)


def graph_predictions(test, args):
    root = args.results / "graphormer_rt"
    checkpoint = root / "checkpoint_best.pt"
    receipt = json.loads((args.results / "graphormer_fit.json").read_text())
    if receipt["checkpoint_sha256"] != digest_file(checkpoint):
        raise ValueError("Graphormer-RT checkpoint differs from the registered fit")
    subprocess.run([args.conda, "run", "--no-capture-output", "-n", args.graph_env, "python", "-m",
                    "src.benchmarks.graphormer_rt.evaluate_report_rp", "--checkpoint", str(checkpoint),
                    "--split", "test", "--data-dir", str(args.assets), "--output-dir", str(root / "external"),
                    "--manifest", str(args.assets / "graph_manifest.csv"), "--seed", "23", "--split-seed", "23",
                    "--csv", str(args.assets / "report_rp.csv"), "--metadata", str(args.assets / "RP_metadata.pickle"),
                    "--criterion", "mse_rt", "--encoder-ffn-embed-dim", "512"],
                   env=graph_env_for(args.assets, args.results, False), check=True)
    pred = pd.read_csv(root / "external/predictions.csv", dtype={"Method": str}).rename(
        columns={"SMILES": "smiles.std", "Method": "dir_id", "True RT": "reported_rt", "Predicted RT": "pred_rt"})
    joined = test.merge(pred, on=["dir_id", "smiles.std"], how="outer", validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all() or not np.allclose(joined.rt, joined.reported_rt, rtol=0, atol=0.002):
        raise ValueError("Graphormer-RT inference did not match the frozen test rows")
    return joined.set_index("sample_id").pred_rt.reindex(test.sample_id).to_numpy()


def infer(args, protocol, models):
    test = tsv(args.assets / "test.tsv", dtype={"dir_id": str})
    for model in models:
        path = args.results / f"{model}.predictions.tsv"
        if path.exists():
            continue
        predictions = graph_predictions(test, args) if model == "graphormer_rt" else chroma_predictions(model, test, args, protocol)
        if len(predictions) != len(test) or not np.isfinite(predictions).all():
            raise ValueError(f"Nonfinite or missing predictions for {model}")
        output = test[["sample_id", "dir_id", "cc_id", "molecule_id", "smiles.std", "inchi.std",
                       "rt", "molecule_seen", "decision", "population"]].assign(
            pred_rt=predictions, model=model, configuration=model, seed=23 if model == "graphormer_rt" else 42)
        output.to_csv(path.with_suffix(".tmp"), sep="\t", index=False)
        path.with_suffix(".tmp").replace(path)


def aggregate(assets, results):
    test = tsv(assets / "test.tsv", dtype={"dir_id": str}).set_index("sample_id", verify_integrity=True)
    keys = ["dir_id", "cc_id", "molecule_id", "smiles.std", "inchi.std", "rt", "molecule_seen", "decision", "population"]
    predictions = []
    for model in MODELS:
        rows = tsv(results / f"{model}.predictions.tsv", dtype={"dir_id": str}).set_index("sample_id", verify_integrity=True)
        if set(rows.index) != set(test.index) or not rows.model.eq(model).all() or not np.isfinite(rows.pred_rt).all():
            raise ValueError(f"Prediction cohort differs for {model}")
        pd.testing.assert_frame_equal(rows.reindex(test.index)[keys], test[keys], check_dtype=False)
        predictions.append(rows.reset_index())
    frame = pd.concat(predictions, ignore_index=True)
    tables = {name: [] for name in ("global", "by_condition", "by_molecular_overlap", "paired_conditions", "paired_summary")}
    for status in ("main", "auxiliary"):
        subset = frame[frame.decision.eq(status)]
        populations = {"retained": subset[subset.population.eq("retained")]}
        early_conditions = subset.loc[subset.population.eq("early"), "cc_id"]
        if len(early_conditions):
            matched = subset[subset.cc_id.isin(early_conditions)]
            populations.update(retained_matched=matched[matched.population.eq("retained")], including_early=matched)
        for population, cohort in populations.items():
            if cohort.empty:
                continue
            labels = {"classification": status, "cohort": population}
            per_condition = []
            global_mae = {}
            for model, rows in cohort.groupby("model"):
                metrics = calculate_metrics(rows)
                global_mae[model] = metrics["mae_s"]
                by_cc = pd.DataFrame([{"cc_id": key, **calculate_metrics(group)} for key, group in rows.groupby("cc_id")])
                largest = by_cc.loc[by_cc.n_observations.idxmax()]
                tables["global"].append({**labels, "model": model, **metrics,
                    "mae_equal_weight_conditions_s": by_cc.mae_s.mean(), "largest_condition": largest.cc_id,
                    "largest_condition_fraction": largest.n_observations / len(rows)})
                per_condition.append(by_cc.assign(model=model))
                for seen, group in rows.groupby("molecule_seen"):
                    tables["by_molecular_overlap"].append({**labels, "model": model, "molecule_seen": seen, **calculate_metrics(group)})
            per_condition = pd.concat(per_condition)
            tables["by_condition"].extend(per_condition.assign(**labels).to_dict("records"))
            wide = per_condition.pivot(index="cc_id", columns="model", values="mae_s")
            for left, right in combinations(MODELS, 2):
                delta = wide[left] - wide[right]
                pair = {**labels, "candidate": left, "reference": right}
                tables["paired_conditions"].extend([{"cc_id": cc, "delta_mae_s": value, **pair} for cc, value in delta.items()])
                tables["paired_summary"].append({**pair, "delta_global_mae_s": global_mae[left] - global_mae[right],
                    "delta_equal_weight_mae_s": delta.mean(), "candidate_wins": int(delta.lt(0).sum()),
                    "reference_wins": int(delta.gt(0).sum()), "ties": int(delta.eq(0).sum())})
    frame.to_csv(results / "predictions.tsv", sep="\t", index=False)
    for name, table in tables.items():
        pd.DataFrame(table).to_csv(results / f"{name}.tsv", sep="\t", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["fit", "reuse", "infer", "aggregate"])
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--graph-env", default="Yixi_tfg_graphortmer_oficial")
    parser.add_argument("--chroma-checkpoints", type=Path, default=Path("logs/cc_ablations"))
    parser.add_argument("--graph-checkpoint", type=Path, help="Historical Graphormer-RT checkpoint with confirmed fold 0 provenance")
    parser.add_argument("--conda", default=str(Path.home() / "miniconda3/bin/conda"))
    args = parser.parse_args()
    args.assets, args.results = args.assets.resolve(), args.results.resolve()
    if args.results.is_relative_to(args.assets):
        raise ValueError("Keep results outside the frozen asset directory")
    if args.phase == "reuse" and args.graph_checkpoint is None:
        parser.error("Pass the confirmed Graphormer-RT checkpoint with --graph-checkpoint")
    if args.phase in {"infer", "aggregate"} and not (args.results / "protocol.json").is_file():
        parser.error("Run reuse or fit before infer or aggregate")
    protocol = freeze(args.assets, args.results, args.graph_env)
    if args.phase == "fit":
        fit_models(args, protocol, args.models)
    elif args.phase == "reuse":
        reuse_checkpoints(args, protocol)
    elif args.phase == "infer":
        infer(args, protocol, args.models)
    else:
        aggregate(args.assets, args.results)


if __name__ == "__main__":
    main()
