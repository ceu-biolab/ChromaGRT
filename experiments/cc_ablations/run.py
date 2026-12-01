"""Run the fixed CC ablations or separately fit and evaluate their checkpoints."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
from importlib.metadata import version
import json
from pathlib import Path
from time import monotonic

import joblib
import numpy as np
import pandas as pd
import torch

from experiments.cc_ablations.compatibility import compatible_protocol
from experiments.cc_ablations.data import (
    SPLIT_FILES,
    column_status,
    digest_file,
    fit_preprocessor,
    read_manifest,
    read_raw_conditions,
    read_split,
    validate_fold,
)
from experiments.cc_ablations.matrix import DEFAULT_SEEDS, VARIANTS, model_config
from experiments.cc_ablations.metrics import calculate_metrics
from experiments.condition_path_ablations.chromagrt_ablation_model import ABLATION_MODELS
from src.training.functions.splitted_sets_functions import get_res_table
from src.training.model_backends.chromagrt_backend import (
    load_chromagrt_predictor,
    predict_chromagrt,
    train_chromagrt,
)
from src.training.model_backends.chromagrt_defaults import (
    EARLY_STOPPING_PATIENCE,
    FFN_DIM,
    HIDDEN_DIM,
    MAX_DISTANCE,
    NUM_HEADS,
    NUM_LAYERS,
    WEIGHT_DECAY,
)
from src.training.model_backends.chromagrt_model import ChromaGRTRegressor


DEFAULT_MANIFEST_DIR = Path("fold_manifests/article-v1")
ARCHITECTURE = {
    "hidden_dim": HIDDEN_DIM, "num_heads": NUM_HEADS, "num_layers": NUM_LAYERS,
    "ffn_dim": FFN_DIM, "max_distance": MAX_DISTANCE, "weight_decay": WEIGHT_DECAY,
    "early_stopping_patience": EARLY_STOPPING_PATIENCE, "monitor": "val_mae",
}


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


@contextmanager
def lock_job(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def read_durations(path, condition_ids):
    if path is None:
        return None
    durations = pd.read_csv(path, sep="\t", dtype={"cc_id": str}).set_index("cc_id").duration_seconds
    if (
        not durations.index.is_unique or not durations.index.isin(condition_ids).all()
        or durations.empty or not np.isfinite(durations).all() or durations.le(0).any()
    ):
        raise ValueError("Method durations must be positive, finite and keyed by unique cc_id")
    return durations


def _subsample(frame, rows_per_condition):
    if rows_per_condition is None:
        return frame
    return frame.groupby("cc_id", sort=False).head(rows_per_condition).reset_index(drop=True)


def _job_spec(args, name, fold, seed, shared, split_report):
    accelerator = args.accelerator
    if accelerator == "auto":
        accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    config = model_config(name, seed, accelerator, args.max_epochs, args.num_workers)
    return {
        "variant": name,
        "seed": seed,
        "fold": fold,
        "inner_validation_base_fold": (fold + 1) % shared["n_folds"],
        "model": config,
        "condition_path": VARIANTS[name].condition_path,
        "metadata": VARIANTS[name].metadata,
        "architecture": ARCHITECTURE,
        "splits": split_report,
        "protocol": shared,
    }


def _run_job(directory, spec, args, raw, durations, test_report):
    fold = spec["fold"]
    fit_done = directory / "fit.json"
    test_done = directory / "metrics.json"
    processor_path = directory / "preprocessing.joblib"
    model_class = ABLATION_MODELS.get(spec["condition_path"], ChromaGRTRegressor)
    identities = raw["column_identity"]
    with lock_job(directory):
        job_path = directory / "run.json"
        if job_path.exists():
            saved = json.loads(job_path.read_text())
            saved["protocol"] = compatible_protocol(saved["variant"], saved["protocol"])
            if saved != json.loads(json.dumps(spec)):
                raise ValueError(f"Run inputs or settings changed for {directory}; use a different results root")
        else:
            write_json(job_path, spec)

        fit_exists = fit_done.is_file()
        if args.phase in {"all", "fit"} and not fit_exists:
            raw_train = _subsample(read_split(args.asset_dir, fold, "train"), args.smoke_rows_per_condition)
            raw_val = _subsample(read_split(args.asset_dir, fold, "valid"), args.smoke_rows_per_condition)
            config = dict(spec["model"])
            train, processor = fit_preprocessor(raw_train, config, spec["metadata"], raw, args.descriptors)
            val = processor.transform(raw_val, raw)
            bundle = train_chromagrt(
                train, val, config, str(directory), save_model=False, model_class=model_class,
                condition_columns=processor.condition_columns, resumable=True,
            )
            model = bundle["model"]
            checkpoint = Path(bundle["best_checkpoint_path"])
            if not checkpoint.is_file():
                raise RuntimeError(f"No best validation checkpoint for {directory}")
            target_scaler = bundle["target_scaler"]
            joblib.dump((processor, target_scaler), processor_path)
            write_json(fit_done, {
                "model": bundle["config"],
                "condition_columns": processor.condition_columns,
                "column_vocabulary": processor.vocabulary,
                "usp_observed_in_training": processor.usp_observed,
                "column_identity_field": "column.name",
                "unknown_column_feature": "column_onehot_unknown" if spec["metadata"] == "column_onehot" else None,
                "target_scaler": asdict(target_scaler),
                "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "training_seconds": bundle["fit_seconds"],
                "epochs_completed": int(bundle["trainer"].current_epoch),
                "best_validation_mae": bundle["best_validation_mae"],
                "best_checkpoint": checkpoint.name,
                "observations": {"train": len(train), "valid": len(val)},
            })
            print(f"Fit {directory} in {bundle['fit_seconds']:.1f} s", flush=True)

        if args.phase == "fit":
            if fit_exists:
                print(f"Fit completed previously: {directory}", flush=True)
            return
        if test_done.exists():
            evaluation = json.loads(test_done.read_text())
            if evaluation["test_split"] != test_report or evaluation["predictions_sha256"] != digest_file(
                directory / "predictions.tsv"
            ):
                raise ValueError(f"Completed test inputs or predictions changed for {directory}")
            print(f"Completed previously: {directory}", flush=True)
            return
        if not fit_done.exists():
            raise FileNotFoundError(f"Fit the job before evaluation: {directory}")

        fit = json.loads(fit_done.read_text())
        processor, target_scaler = joblib.load(processor_path)
        # The project can be relocated between fit and evaluation.
        processor.descriptor_path = args.descriptors
        test = _subsample(read_split(args.asset_dir, fold, "test"), args.smoke_rows_per_condition)
        transformed = processor.transform(test, raw)
        bundle = load_chromagrt_predictor(
            directory / fit["best_checkpoint"], processor.condition_columns,
            target_scaler, fit["model"], model_class,
        )
        start = monotonic()
        predicted = predict_chromagrt(bundle, transformed).reshape(-1)
        inference_seconds = monotonic() - start
        if len(predicted) != len(test) or not np.isfinite(predicted).all():
            raise ValueError(f"Missing or nonfinite test predictions for {directory}")
        results = get_res_table(test, predicted, "", save_results=False).copy()
        results["sample_id"] = test.sample_id
        results["column_status"] = column_status(test, identities, processor.vocabulary)
        if durations is not None:
            results["duration_seconds"] = test.cc_id.map(durations)
        results.to_csv(directory / "predictions.tmp", sep="\t", index=False)
        (directory / "predictions.tmp").replace(directory / "predictions.tsv")

        write_json(test_done, {
            **calculate_metrics(results),
            "inference_seconds": inference_seconds,
            "predictions_sha256": digest_file(directory / "predictions.tsv"),
            "test_split": test_report,
        })
        print(f"Evaluated {directory} on {len(results)} observations", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--asset-dir", type=Path, help="CC scenario directory, defaults under --data-root")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_DIR / "cc_10fold.tsv")
    parser.add_argument("--condition-map", type=Path, default=DEFAULT_MANIFEST_DIR / "cc_id_to_dir_id.tsv")
    parser.add_argument("--raw-columns", type=Path)
    parser.add_argument("--raw-gradients", type=Path)
    parser.add_argument("--descriptors", type=Path)
    parser.add_argument("--method-durations", type=Path, help="Optional TSV with cc_id and duration_seconds")
    parser.add_argument("--results", type=Path, default=Path("logs/cc_ablations"))
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--folds", nargs="+", type=int)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--phase", choices=("plan", "verify", "fit", "test", "all"), default="all")
    parser.add_argument("--accelerator", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--max-epochs", type=int, default=250)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--smoke-rows-per-condition", type=int, help="Take the first N rows per condition in each split")
    args = parser.parse_args(argv)
    if args.max_epochs < 1 or args.num_workers < 0 or any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("Epochs must be positive, worker count nonnegative and seeds unsigned 32-bit integers")
    if args.smoke_rows_per_condition is not None and args.smoke_rows_per_condition < 1:
        parser.error("--smoke-rows-per-condition must be positive")
    if any(len(set(values)) != len(values) for values in (args.variants, args.folds or [], args.seeds)):
        parser.error("Select any variant, fold or seed at most once")
    raw_root = args.data_root / "RepoRT_RP" / "raw_data"
    args.asset_dir = (args.asset_dir or args.data_root / "benchmarks" / "article-v1" / "cc").resolve()
    args.descriptors = (args.descriptors or args.data_root / "complete_moldesc.tsv").resolve()
    args.raw_columns = args.raw_columns or raw_root / "raw_cc_data.tsv"
    args.raw_gradients = args.raw_gradients or raw_root / "raw_grad_data.tsv"
    args.results = args.results.resolve()
    return args


def main(argv=None):
    args = parse_args(argv)
    manifest = read_manifest(args.manifest)
    base_folds = sorted(int(fold) for fold in manifest.base_fold.unique())
    folds = args.folds or base_folds
    if not set(folds).issubset(base_folds):
        raise ValueError(f"Selected folds must be in {base_folds}")

    if args.phase == "plan":
        print(json.dumps({
            "trainings": len(args.variants) * len(folds) * len(args.seeds),
            "folds": folds, "seeds": args.seeds,
            "variants": {name: asdict(VARIANTS[name]) for name in args.variants},
            "max_epochs": args.max_epochs,
            "smoke_rows_per_condition": args.smoke_rows_per_condition,
        }, indent=2))
        return

    raw = read_raw_conditions(args.condition_map, args.raw_columns, args.raw_gradients, manifest.cc_id.unique())
    verified_splits = ("train", "valid") if args.phase == "fit" else SPLIT_FILES
    reports = {fold: validate_fold(args.asset_dir, manifest, fold, raw, verified_splits) for fold in folds}
    for fold, report in reports.items():
        counts = ", ".join(
            f"{split} {counts['observations']} observations / {counts['conditions']} conditions"
            for split, counts in report.items()
        )
        print(f"Fold {fold}: {counts}", flush=True)
    if args.phase == "verify":
        return

    durations = read_durations(args.method_durations, raw.index)
    source_paths = {
        "manifest": args.manifest,
        "condition_map": args.condition_map,
        "raw_columns": args.raw_columns,
        "raw_gradients": args.raw_gradients,
        "descriptors": args.descriptors,
        "method_durations": args.method_durations,
    }
    root = Path(__file__).resolve().parents[2]
    backend = root / "src" / "training" / "model_backends"
    training_sources = [
        Path(__file__), Path(__file__).with_name("data.py"), Path(__file__).with_name("matrix.py"),
        root / "src" / "training" / "functions" / "splitted_sets_functions.py",
        root / "src" / "benchmarks" / "shared_folds" / "asset_generation.py",
        root / "src" / "benchmarks" / "graphormer_rt" / "data" / "build_report_rp_inputs.py",
        root / "experiments" / "condition_path_ablations" / "chromagrt_ablation_model.py",
        *sorted(backend.glob("chromagrt_*.py")),
    ]
    shared = {
        "split_rule": "test=k; validation=(k+1) mod n_folds; train=remaining conditions",
        "n_folds": len(base_folds),
        "smoke_rows_per_condition": args.smoke_rows_per_condition,
        "sha256": {key: digest_file(path) if path else None for key, path in source_paths.items()},
        "implementation": {str(path.relative_to(root)): digest_file(path) for path in training_sources},
        "packages": {package: version(package) for package in (
            "lightning", "numpy", "pandas", "rdkit", "scikit-learn", "torch",
        )},
    }
    for fold in folds:
        development = {split: reports[fold][split] for split in ("train", "valid")}
        for seed in args.seeds:
            for name in args.variants:
                spec = _job_spec(args, name, fold, seed, shared, development)
                directory = args.results / name / f"seed_{seed}" / f"fold_{fold}"
                _run_job(directory, spec, args, raw, durations, reports[fold].get("test"))


if __name__ == "__main__":
    main()
