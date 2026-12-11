"""Evaluate saved CC checkpoints from multiple folds on the same external cohort."""

import argparse
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

import pandas as pd

from experiments.cc_ablations import data
from experiments.cc_ablations.graphormer_reference import _read_predictions as audit_graph_rows
from experiments.cc_ablations.run import lock_job, write_json
from src.holdout_cc import release, run
from src.holdout_cc.release import tsv
from src.benchmarks.graphormer_rt.data.build_fold_specific_metadata import (
    METHOD_COLUMN, PHYSICAL_COLUMNS, T0_COLUMN, _apply_physical_imputation,
    _fit_training_means, _metadata_positions, _method_values,
)

FOLDS = release.FOLDS
MODELS = (*run.MODELS, run.SHARED)
METRICS = ("mae_s", "rmse_s", "mre_pct")


def read_json(path):
    return json.loads(path.read_text())


def file_record(path):
    return {"path": str(path), "sha256": data.digest_file(path)}


def verify_file(record):
    path = Path(record["path"])
    if data.digest_file(path) != record["sha256"]:
        raise ValueError(f"Registered input changed: {path}")
    return path


def fold_dir(args, fold):
    return args.results / f"fold_{fold}"


def initialize(args):
    asset_protocol = run.validate_assets(args.assets)
    settings = {
        "assets": file_record(args.assets / "protocol.json"),
        "models": list(MODELS),
        "folds": list(FOLDS),
        "graph_env": args.graph_env,
        "implementation": [file_record(path.resolve()) for path in (
            Path(__file__), Path(run.__file__),
            Path("src/benchmarks/graphormer_rt/evaluate_report_rp.py"),
            Path("src/benchmarks/graphormer_rt/data/build_fold_specific_metadata.py"),
        )],
    }
    receipt = args.results / "protocol.json"
    if args.phase != "prepare" and not receipt.is_file():
        raise ValueError("Prepare the selected folds before inference or aggregation")
    with lock_job(args.results):
        if receipt.is_file():
            if read_json(receipt) != settings:
                raise ValueError(
                    "The multi-fold evaluation protocol changed. Use the published ZIP in a fresh results directory."
                )
        else:
            if any(path.name != ".lock" for path in args.results.iterdir()):
                raise ValueError("Choose a fresh multi-fold results directory")
            write_json(receipt, settings)
    return asset_protocol


def historical_graph(article, fold, checkpoint_dir):
    checkpoint = checkpoint_dir / "checkpoint_best.pt"
    config = run.validate_graph_checkpoint(checkpoint)
    if Path(config["checkpoint"]["save_dir"]).name != f"fold_{fold}":
        raise ValueError(f"Graphormer-RT checkpoint declares another fold: {checkpoint}")
    manifest_path = article / "graphormer_rt_manifests" / f"fold_{fold}_graphormer_rt_manifest.csv"
    manifest = pd.read_csv(manifest_path, dtype={"method_id": str})
    if manifest.sample_id.duplicated().any() or manifest.row_index.duplicated().any() or set(manifest.split) != {"train", "valid", "test"}:
        raise ValueError(f"Invalid Graphormer-RT split manifest: {manifest_path}")

    evidence = {"manifest": file_record(manifest_path)}
    for split in ("train", "valid", "test"):
        historical_predictions = None
        if split != "train":
            evaluation = checkpoint_dir / f"eval_{split}"
            historical_predictions = evaluation / "predictions.csv"
            metrics = read_json(evaluation / "metrics.json")
            if (
                metrics["split"] != split or int(metrics.get("seed", metrics["split_seed"])) != 23
                or Path(metrics["manifest"]).name != manifest_path.name
                or Path(metrics["checkpoint"]).parts[-2:] != checkpoint.parts[-2:]
            ):
                raise ValueError(f"Historical Graphormer-RT evaluation differs from fold {fold} {split}")
            evidence[f"{split}_metrics"] = file_record(evaluation / "metrics.json")
            evidence[f"{split}_predictions"] = file_record(historical_predictions)
        table = data.read_split(article, fold, split, usecols=[
            "sample_id", "row_index", METHOD_COLUMN, "smiles.std", "rt",
        ], converters={METHOD_COLUMN: str})
        audit_graph_rows(historical_predictions, table, manifest, split, fold)

    historical_meta = article / "graphormer_rt_fold_data"
    evidence["training_metadata"] = file_record(historical_meta / f"fold_{fold}" / "RP_metadata.pickle")
    evidence["training_metadata_summary"] = file_record(historical_meta / "summary.json")
    return checkpoint, evidence


def external_graph_metadata(assets, test, means):
    with (assets / "RP_metadata.pickle").open("rb") as source:
        metadata = pickle.load(source)
    raw_physical = test[["dir_id", "cc_id", *PHYSICAL_COLUMNS, T0_COLUMN]].drop_duplicates()
    filled = _apply_physical_imputation(raw_physical.rename(columns={"dir_id": METHOD_COLUMN}), means)
    by_method = _method_values(filled)
    positions = _metadata_positions(metadata)
    if set(metadata) - {"1"} != set(by_method):
        raise ValueError("Graphormer-RT metadata and frozen external methods differ")
    for method, fields in by_method.items():
        for field, position in positions.items():
            metadata[method][position] = fields[field]
    return metadata


def register_fold(args, asset_protocol, article, manifest, raw, test, fold):
    directory = fold_dir(args, fold)
    report = data.validate_fold(article, manifest, fold, raw)
    splits = {split: file_record(data.split_path(article, fold, split)) for split in report}
    if any(entry["sha256"] != report[split]["sha256"] for split, entry in splits.items()):
        raise ValueError(f"Original split changed during validation for fold {fold}")
    if fold == 0 and any(splits[split] != asset_protocol["files"][split] for split in ("train", "valid")):
        raise ValueError("Fold 0 does not match the original external evaluation")
    protocol = {"files": {**asset_protocol["files"], **splits}}
    artifacts = {}
    for model in (*run.CHROMA, run.SHARED):
        _, copies = run.chroma_checkpoint_files(args, protocol, model, fold)
        artifacts[model] = {path.name: file_record(path) for path in copies.values()}

    graph, evidence = historical_graph(article, fold, args.graph_checkpoints / f"fold_{fold}")
    train = tsv(Path(splits["train"]["path"]), usecols=["cc_id", *PHYSICAL_COLUMNS])
    means, n_conditions = _fit_training_means(train)
    old_summary = read_json(Path(evidence["training_metadata_summary"]["path"]))
    historical = next(entry for entry in old_summary["folds"] if entry["fold"] == f"fold_{fold}")
    if means != historical["means"] or n_conditions != historical["training_conditions"]:
        raise ValueError(f"Graphormer-RT imputation differs from the original training fold {fold}")

    metadata = external_graph_metadata(args.assets, test, means)
    if fold == 0:
        with (args.assets / "RP_metadata.pickle").open("rb") as source:
            if metadata != pickle.load(source):
                raise ValueError("Regenerated external Graphormer-RT metadata differ for fold 0")
    path = directory / "RP_metadata.pickle"
    content = pickle.dumps(metadata, protocol=4)
    if path.exists() and path.read_bytes() != content:
        raise ValueError(f"External Graphormer-RT metadata changed for fold {fold}")
    if not path.exists():
        temp = path.with_suffix(".tmp")
        temp.write_bytes(content)
        temp.replace(path)
    artifacts["graphormer_rt"] = {"checkpoint_best.pt": file_record(graph), path.name: file_record(path)}
    receipt = {
        "fold": fold, "splits": splits, "artifacts": artifacts, "graphormer_evidence": evidence,
        "graphormer_imputation": {"means": means, "training_conditions": n_conditions},
    }
    registered = directory / "registered.json"
    if registered.exists():
        if read_json(registered) != receipt:
            raise ValueError(f"Registration changed for fold {fold}")
    else:
        write_json(registered, receipt)
    return receipt


def fold_test(test, receipt):
    train_path = verify_file(receipt["splits"]["train"])
    seen = tsv(train_path, usecols=["inchi.std"])["inchi.std"]
    return test.assign(molecule_seen=test["inchi.std"].isin(seen))


def prediction_path(directory, model):
    return directory / f"{model}.predictions.tsv"


def completion(directory, model):
    return directory / f"{model}.completed.json"


def record_prediction(directory, model, source=None):
    entry = {
        "registered_sha256": data.digest_file(directory / "registered.json"),
        "predictions_sha256": data.digest_file(prediction_path(directory, model)),
    }
    if source is not None:
        entry["imported_from"] = str(source)
    write_json(completion(directory, model), entry)


def checked_prediction(directory, model, test):
    path = prediction_path(directory, model)
    entry = read_json(completion(directory, model))
    if (entry["registered_sha256"] != data.digest_file(directory / "registered.json")
        or entry["predictions_sha256"] != data.digest_file(path)):
        raise ValueError(f"Completed prediction changed: {path}")
    return run.read_predictions(path, model, test.set_index("sample_id", verify_integrity=True))


def import_fold_zero(args, receipt, test):
    previous = args.reuse_fold_zero
    if not (previous / "protocol.json").is_file() or args.results.is_relative_to(previous):
        raise ValueError("Pass the existing four-model fold 0 evaluation in a separate directory")
    run.freeze(args.assets, previous, args.graph_env, extended=True)
    imported = read_json(previous / "reused_predictions.json")
    base_roots = {Path(entry["source"]).parent for entry in imported.values()}
    if len(base_roots) != 1:
        raise ValueError("Fold 0 predictions have different original result directories")
    base = base_roots.pop()
    if not (base / "protocol.json").is_file():
        raise ValueError("Missing original fold 0 evaluation protocol")
    run.freeze(args.assets, base, args.graph_env)
    base_checkpoints = read_json(base / "reused_checkpoints.json")
    added_checkpoints = read_json(previous / "reused_checkpoints.json")
    directory = fold_dir(args, 0)
    indexed = test.set_index("sample_id", verify_integrity=True)
    copies = {}
    for model in MODELS:
        if model == "graphormer_rt":
            recorded = {"checkpoint_best.pt": base_checkpoints["graphormer_rt/checkpoint_best.pt"]}
        else:
            checkpoints = added_checkpoints if model == run.SHARED else base_checkpoints
            recorded = {name: checkpoints[f"chromagrt/{model}/seed_42/fold_0/{name}"]
                        for name in receipt["artifacts"][model]}
        for name, entry in recorded.items():
            if entry["sha256"] != receipt["artifacts"][model][name]["sha256"]:
                raise ValueError(f"Cannot import fold 0: {model}/{name} differs from the registered input")

        source = prediction_path(previous, model)
        if model in run.MODELS and data.digest_file(source) != imported[source.name]["sha256"]:
            raise ValueError(f"Cannot import changed fold 0 predictions: {source}")
        run.read_predictions(source, model, indexed)
        copies[prediction_path(directory, model)] = source
    run.copy_registered_files(copies)
    for model in MODELS:
        record_prediction(directory, model, prediction_path(previous, model))


def prepare(args, asset_protocol, test):
    article = Path(asset_protocol["files"]["train"]["path"]).parents[2]
    items = {name: verify_file(asset_protocol["files"][name])
             for name in ("original_manifest", "original_map", "original_raw_cc", "original_raw_grad")}
    manifest = data.read_manifest(items["original_manifest"])
    if tuple(sorted(manifest.base_fold.unique())) != FOLDS:
        raise ValueError("Unexpected number of original CC folds")
    raw = data.read_raw_conditions(items["original_map"], items["original_raw_cc"], items["original_raw_grad"],
                                   manifest.cc_id.unique())
    for fold in args.folds:
        with lock_job(fold_dir(args, fold)):
            receipt = register_fold(args, asset_protocol, article, manifest, raw, test, fold)
            if fold == 0 and args.reuse_fold_zero is not None:
                import_fold_zero(args, receipt, fold_test(test, receipt))
            print(f"Prepared fold {fold}", flush=True)


def infer(args, test):
    for fold in args.folds:
        directory = fold_dir(args, fold)
        with lock_job(directory):
            receipt = read_json(directory / "registered.json")
            cohort = fold_test(test, receipt)
            train_path = Path(receipt["splits"]["train"]["path"])
            for model in MODELS:
                if completion(directory, model).exists():
                    checked_prediction(directory, model, cohort)
                    print(f"Verified completed prediction for fold {fold}, {model}", flush=True)
                    continue
                artifacts = {name: verify_file(entry) for name, entry in receipt["artifacts"][model].items()}
                print(f"Predicting fold {fold}, {model}", flush=True)
                predict_model(args, directory, model, artifacts, cohort, train_path)


def predict_model(args, directory, model, artifacts, cohort, schema):
    if model == "graphormer_rt":
        predicted = run.predict_graph_checkpoint(
            cohort, args, artifacts["checkpoint_best.pt"], artifacts["RP_metadata.pickle"],
            directory / "graphormer_rt",
        )
    else:
        fit = read_json(artifacts["fit.json"])
        if fit["best_checkpoint"] not in artifacts:
            raise ValueError(f"The selected checkpoint for {model} is absent from the registration")
        predicted = run.predict_chroma_checkpoint(
            model, cohort, args.assets, artifacts["fit.json"].parent, fit, schema,
        )
    run.write_prediction_file(prediction_path(directory, model), cohort, predicted, model)
    record_prediction(directory, model)


def save_table(directory, name, table):
    path = directory / f"{name}.tsv"
    temp = path.with_suffix(".tmp")
    table.to_csv(temp, sep="\t", index=False)
    temp.replace(path)


def summarize(args, test, overlap=None):
    tables_by_fold = {}
    for fold in args.folds:
        directory = fold_dir(args, fold)
        with lock_job(directory):
            receipt = read_json(directory / "registered.json")
            cohort = (fold_test(test, receipt) if overlap is None
                      else test.assign(molecule_seen=overlap[fold].to_numpy()))
            rows = pd.concat([checked_prediction(directory, model, cohort) for model in MODELS], ignore_index=True)
        for name, table in run.metric_tables(rows, MODELS).items():
            tables_by_fold.setdefault(name, []).append(table.assign(fold=fold))

    tables = {name: pd.concat(parts, ignore_index=True) for name, parts in tables_by_fold.items()}
    keys = ["classification", "cohort", "model"]
    by_model = tables["global"].groupby(keys).agg(
        n_folds=("fold", "size"),
        **{f"{metric}_{stat}": (metric, stat) for metric in METRICS for stat in ("mean", "std")},
        mae_equal_weight_conditions_s_mean=("mae_equal_weight_conditions_s", "mean"),
    ).reset_index()
    paired = tables["paired_summary"].assign(
        candidate_fold_win=lambda rows: rows.delta_global_mae_s.lt(0),
        reference_fold_win=lambda rows: rows.delta_global_mae_s.gt(0),
        fold_tie=lambda rows: rows.delta_global_mae_s.eq(0),
    )
    pair_keys = ["classification", "cohort", "candidate", "reference"]
    pairs = paired.groupby(pair_keys).agg(
        n_folds=("fold", "size"), delta_mae_s_mean=("delta_global_mae_s", "mean"),
        delta_mae_s_std=("delta_global_mae_s", "std"),
        candidate_fold_wins=("candidate_fold_win", "sum"),
        reference_fold_wins=("reference_fold_win", "sum"), fold_ties=("fold_tie", "sum"),
    ).reset_index()

    output = args.results / "summaries" / ("all_folds" if tuple(args.folds) == FOLDS
                                          else "folds_" + "_".join(map(str, args.folds)))
    with lock_job(output):
        for name, table in tables.items():
            save_table(output, f"{name}_by_fold", table)
        save_table(output, "model_summary", by_model)
        save_table(output, "paired_across_folds", pairs)
    print(f"Summary for folds {', '.join(map(str, args.folds))}: {output}", flush=True)


def release_registration(index, fold):
    entry = index[str(fold)]
    if set(entry["models"]) != set(MODELS):
        raise ValueError(f"Unexpected checkpoint models in fold {fold}")
    graph_metadata = f"data/graphormer_metadata/fold_{fold}.pickle"
    if entry["graphormer_metadata"] != graph_metadata:
        raise ValueError(f"Graphormer-RT metadata belong to a different fold: {fold}")
    artifacts = {}
    for model, records in entry["models"].items():
        root = Path(f"fold_{fold}") if model == "graphormer_rt" else Path(model, "seed_42", f"fold_{fold}")
        if any(len(release.member_path(name).parts) != 1 for name in records):
            raise ValueError(f"Invalid checkpoint file name for {model} in fold {fold}")
        artifacts[model] = {
            name: {"path": (root / name).as_posix(), "sha256": digest}
            for name, digest in records.items()
        }
    return {"fold": fold, "graphormer_metadata": graph_metadata, "artifacts": artifacts}


def release_checkpoints(args, model, registration):
    root = args.graph_checkpoints if model == "graphormer_rt" else args.chroma_checkpoints
    files = {
        name: verify_file({**record, "path": root / record["path"]})
        for name, record in registration["artifacts"][model].items()
    }
    if model == "graphormer_rt":
        files["RP_metadata.pickle"] = args.results / "release" / registration["graphormer_metadata"]
    return files


def initialize_release(args):
    directory = args.results / "release"
    receipt = args.results / "protocol.json"
    archive_hash = data.digest_file(args.release)
    with lock_job(args.results):
        if receipt.is_file():
            saved = read_json(receipt)
            settings = {
                "release_sha256": archive_hash, "graph_env": args.graph_env,
                "release_index_sha256": data.digest_file(directory / "checksums.json"),
            }
            if saved != settings:
                raise ValueError("The evaluation release or environment changed")
        else:
            if args.phase != "prepare" or any(p.name != ".lock" for p in args.results.iterdir()):
                raise ValueError("Prepare the ZIP in a fresh results directory")
            with TemporaryDirectory(dir=args.results) as tmp:
                staged = Path(tmp)
                release.extract(args.release, staged)
                release.verify(staged)
                release.load_cohort(staged)
                index = read_json(staged / "checkpoint_manifest.json")
                for fold in args.folds:
                    registration = release_registration(index, fold)
                    for model in MODELS:
                        release_checkpoints(args, model, registration)
                if data.digest_file(args.release) != archive_hash:
                    raise ValueError("The hold-out ZIP changed during preparation")
                staged.rename(directory)
            write_json(receipt, {
                "release_sha256": archive_hash, "graph_env": args.graph_env,
                "release_index_sha256": data.digest_file(directory / "checksums.json"),
            })
    release.verify(directory)
    return directory


def replay(args):
    directory = initialize_release(args)
    args.assets = directory / "data"
    test, overlap = release.load_cohort(directory)
    index = read_json(directory / "checkpoint_manifest.json")
    if args.phase == "aggregate":
        for fold in args.folds:
            if read_json(fold_dir(args, fold) / "registered.json") != release_registration(index, fold):
                raise ValueError(f"Checkpoint registration differs from the release for fold {fold}")
        summarize(args, test, overlap)
        return
    for fold in args.folds:
        payload = release_registration(index, fold)
        result = fold_dir(args, fold)
        with lock_job(result):
            registration = result / "registered.json"
            if registration.exists():
                if read_json(registration) != payload:
                    raise ValueError(f"Checkpoint registration changed for fold {fold}")
            else:
                write_json(registration, payload)
            if args.phase == "prepare":
                for model in MODELS:
                    release_checkpoints(args, model, payload)
                print(f"Prepared fold {fold}", flush=True)
                continue
            cohort = test.assign(molecule_seen=overlap[fold].to_numpy())
            for model in MODELS:
                if completion(result, model).exists():
                    checked_prediction(result, model, cohort)
                    print(f"Verified completed prediction for fold {fold}, {model}", flush=True)
                    continue
                files = release_checkpoints(args, model, payload)
                print(f"Predicting fold {fold}, {model}", flush=True)
                predict_model(args, result, model, files, cohort, args.assets / "train_schema.tsv")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "infer", "aggregate"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--release", type=Path, help="Published post-0392 hold-out ZIP")
    source.add_argument("--assets", type=Path, help="Local snapshot for manually registered evaluations")
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--folds", nargs="+", type=int, choices=FOLDS, default=FOLDS)
    parser.add_argument("--chroma-checkpoints", type=Path, default=Path("logs/cc_ablations"))
    parser.add_argument("--graph-checkpoints", type=Path,
                        default=Path("logs/benchmarks/graphormer_rt_cc_corrected_20260923_033253"))
    parser.add_argument("--reuse-fold-zero", type=Path, help="Import the completed four-model fold 0 evaluation")
    parser.add_argument("--graph-env", default="Yixi_tfg_graphortmer_oficial")
    parser.add_argument("--conda", default=str(Path.home() / "miniconda3/bin/conda"))
    args = parser.parse_args(argv)
    args.folds = sorted(set(args.folds))
    args.results = args.results.resolve()
    args.graph_checkpoints = args.graph_checkpoints.resolve()
    args.chroma_checkpoints = args.chroma_checkpoints.resolve()
    if any(args.results.is_relative_to(root) for root in (args.graph_checkpoints, args.chroma_checkpoints)):
        parser.error("Keep results outside the frozen asset and checkpoint directories")
    if args.release is not None:
        if args.reuse_fold_zero is not None:
            parser.error("--reuse-fold-zero is only available for local snapshots")
        args.release = args.release.resolve()
        replay(args)
        return
    args.assets = args.assets.resolve()
    if args.results.is_relative_to(args.assets):
        parser.error("Keep results outside the frozen asset and checkpoint directories")
    if args.reuse_fold_zero is not None:
        if args.phase != "prepare" or 0 not in args.folds:
            parser.error("--reuse-fold-zero requires prepare with fold 0 selected")
        args.reuse_fold_zero = args.reuse_fold_zero.resolve()

    protocol = initialize(args)
    test = tsv(args.assets / "test.tsv", dtype={"dir_id": str})
    if args.phase == "prepare":
        prepare(args, protocol, test)
    elif args.phase == "infer":
        infer(args, test)
    else:
        summarize(args, test)


if __name__ == "__main__":
    main()
