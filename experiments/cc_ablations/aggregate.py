"""Build paper tables from individual CC predictions with observation-level pairing."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.cc_ablations.compatibility import compatible_protocol
from experiments.cc_ablations.data import KEYS, SPLIT_FILES, digest_file, read_manifest, read_raw_conditions, split_path
from experiments.cc_ablations.graphormer_reference import load_reference
from experiments.cc_ablations.matrix import CONTRASTS
from experiments.cc_ablations.metrics import calculate_metrics
from experiments.cc_ablations.run import DEFAULT_MANIFEST_DIR, read_durations


VARIANT_FIELDS = {
    "seed", "condition_normalization", "use_tanaka", "tanaka_block_dropout",
    "excluded_condition_blocks", "excluded_molecular_descriptors",
}


def _tabulate(frame, by, summarize):
    return pd.DataFrame([
        {**dict(zip(by, group if isinstance(group, tuple) else (group,))), **summarize(rows)}
        for group, rows in frame.groupby(by, sort=True, dropna=False)
    ])


def _folds(frame):
    return ",".join(str(fold) for fold in sorted(frame.fold.unique()))


def read_runs(root):
    frames, jobs = [], []
    protocol = None
    splits = {}
    for spec_path in sorted(root.glob("*/seed_*/fold_*/run.json")):
        directory = spec_path.parent
        if not (directory / "metrics.json").is_file():
            continue
        spec = json.loads(spec_path.read_text())
        fit = json.loads((directory / "fit.json").read_text())
        evaluation = json.loads((directory / "metrics.json").read_text())
        current_protocol = {
            **compatible_protocol(spec["variant"], spec["protocol"]),
            "model": {key: value for key, value in spec["model"].items() if key not in VARIANT_FIELDS},
            "architecture": spec["architecture"],
        }
        if protocol is None:
            protocol = current_protocol
        if protocol != current_protocol:
            raise ValueError("The results root mixes input data, training budgets or runtime settings")
        partitions = {**spec["splits"], "test": evaluation["test_split"]}
        previous = splits.setdefault(spec["fold"], partitions)
        if previous != partitions:
            raise ValueError(f"Input splits differ for fold {spec['fold']}")
        path = directory / "predictions.tsv"
        if digest_file(path) != evaluation["predictions_sha256"]:
            raise ValueError(f"Predictions do not match completion record: {path}")
        fields = [*KEYS, "rt", "pred_rt", "column_status", "duration_seconds"]
        predictions = pd.read_csv(path, sep="\t", dtype=dict.fromkeys(KEYS, str), usecols=lambda name: name in fields)
        if (
            len(predictions) != evaluation["n_observations"] or predictions.duplicated(KEYS).any()
            or predictions[KEYS].isna().any().any() or not np.isfinite(predictions[["rt", "pred_rt"]]).all().all()
        ):
            raise ValueError(f"Invalid predictions in {path}")
        labels = {key: spec[key] for key in ("variant", "seed", "fold")}
        frames.append(predictions.assign(**labels))
        jobs.append({
            **labels,
            **{key: fit[key] for key in ("trainable_parameters", "training_seconds", "epochs_completed", "best_validation_mae")},
            "inference_seconds": evaluation["inference_seconds"],
        })
    if not frames:
        raise ValueError(f"No completed evaluations in {root}")
    return pd.concat(frames, ignore_index=True), pd.DataFrame(jobs), protocol, splits


def _pooled_metrics(frame):
    result = calculate_metrics(frame)
    fold_metrics = _tabulate(frame, ["fold"], calculate_metrics)
    weights = fold_metrics.n_observations
    for metric in ("mae_s", "rmse_s", "mre_pct"):
        values = fold_metrics[metric].dropna()
        if len(values):
            mean = np.average(values, weights=weights.loc[values.index])
            result[f"{metric}_fold_sd_weighted"] = np.sqrt(
                np.average((values - mean).pow(2), weights=weights.loc[values.index])
            )
    return {**result, "folds": _folds(frame), "n_folds": len(fold_metrics)}


def _paired(candidate, reference, by):
    keys = [*by, *KEYS]
    columns = [*keys, "rt", "pred_rt", "column_status"]
    joined = candidate[columns].merge(reference[columns], on=keys, how="outer", validate="one_to_one", indicator=True)
    same_cohort = joined["_merge"].eq("both").all()
    if not same_cohort or not np.allclose(joined.rt_x, joined.rt_y, rtol=0, atol=1e-9):
        raise ValueError("Paired comparisons require identical observations and reference RTs")
    if not joined.column_status_x.eq(joined.column_status_y).all():
        raise ValueError("Paired comparisons require identical column strata")
    return joined[keys].assign(
        delta_mae_s=(joined.pred_rt_x - joined.rt_x).abs() - (joined.pred_rt_y - joined.rt_y).abs(),
        column_status=joined.column_status_x,
    )


def _paired_contrasts(frame):
    frames = []
    for name, (variant, reference) in CONTRASTS.items():
        candidate_rows = frame.loc[frame.variant.eq(variant)]
        reference_rows = frame.loc[frame.variant.eq(reference)]
        by = ["seed", "fold"]
        common = candidate_rows[by].drop_duplicates().merge(reference_rows[by].drop_duplicates(), on=by)
        if not common.empty:
            pairs = _paired(candidate_rows.merge(common, on=by), reference_rows.merge(common, on=by), by)
            frames.append(pairs.assign(contrast=name, variant=variant, reference=reference))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _delta_metrics(frame):
    return {
        "delta_mae_s": frame.delta_mae_s.mean(),
        "n_observations": len(frame),
        "n_conditions": frame.cc_id.nunique(),
        "folds": _folds(frame),
    }


def _summarize_seed_variability(per_seed, per_condition, labels, metric):
    summaries = []
    for group, rows in per_seed.groupby([*labels, "folds"], sort=True):
        selection = per_condition
        for key, value in zip(labels, group[:-1]):
            selection = selection.loc[selection[key].eq(value)]
        expected_folds = set(map(int, group[-1].split(",")))
        selection = selection.loc[selection.seed.isin(rows.seed) & selection.fold.isin(expected_folds)]
        condition_seed_means = selection.groupby("cc_id")[metric].mean()
        summaries.append({
            **dict(zip([*labels, "folds"], group)),
            "n_seeds": rows.seed.nunique(),
            "n_conditions": len(condition_seed_means),
            "n_observations_per_seed": int(rows.n_observations.iloc[0]),
            f"{metric}_mean_across_seeds": rows[metric].mean(),
            f"{metric}_sd_across_seeds": rows[metric].std(ddof=1),
            f"{metric}_sd_across_conditions": condition_seed_means.std(ddof=1),
        })
    return pd.DataFrame(summaries)


def _model_tables(frame, jobs):
    fold_metrics = _tabulate(frame, ["variant", "seed", "fold"], calculate_metrics)
    per_seed = _tabulate(frame, ["variant", "seed"], _pooled_metrics)
    training = jobs.groupby(["variant", "seed"]).agg(
        total_training_seconds=("training_seconds", "sum"),
        mean_fold_training_seconds=("training_seconds", "mean"),
        min_trainable_parameters=("trainable_parameters", "min"),
        max_trainable_parameters=("trainable_parameters", "max"),
    )
    per_seed = per_seed.merge(training.reset_index(), on=["variant", "seed"], validate="one_to_one")
    per_condition = _tabulate(frame, ["variant", "seed", "fold", "cc_id", "column_status"], calculate_metrics)
    summary = _summarize_seed_variability(per_seed, per_condition, ["variant"], "mae_s")
    aggregate_metrics = ["rmse_s", "mre_pct", "mae_s_fold_sd_weighted"]
    if "mae_pct_duration" in per_seed:
        aggregate_metrics.append("mae_pct_duration")
    extras = per_seed.groupby(["variant", "folds"])[aggregate_metrics].mean()
    summary = summary.merge(extras.add_suffix("_mean_across_seeds").reset_index(), on=["variant", "folds"])
    resources = per_seed.groupby(["variant", "folds"]).agg(
        mean_fold_training_seconds=("mean_fold_training_seconds", "mean"),
        min_trainable_parameters=("min_trainable_parameters", "min"),
        max_trainable_parameters=("max_trainable_parameters", "max"),
    )
    summary = summary.merge(resources.reset_index(), on=["variant", "folds"])
    tables = {
        "fold_metrics": fold_metrics.merge(jobs, on=["variant", "seed", "fold"], validate="one_to_one"),
        "per_seed": per_seed,
        "per_condition": per_condition,
        "by_column_status": _tabulate(frame, ["variant", "seed", "column_status"], _pooled_metrics),
        "summary": summary,
    }
    contrasts = _paired_contrasts(frame)
    if not contrasts.empty:
        labels = ["contrast", "variant", "reference"]
        by_seed = [*labels, "seed"]
        delta_seed = _tabulate(contrasts, by_seed, _delta_metrics)
        delta_condition = _tabulate(contrasts, [*by_seed, "fold", "cc_id", "column_status"], _delta_metrics)
        tables.update({
            "deltas_per_seed": delta_seed,
            "deltas_per_condition": delta_condition,
            "deltas_by_column_status": _tabulate(contrasts, [*by_seed, "column_status"], _delta_metrics),
            "deltas_summary": _summarize_seed_variability(delta_seed, delta_condition, labels, "delta_mae_s"),
        })
    return tables


def _reference_tables(args, frame, protocol, split_reports):
    manifest = read_manifest(args.manifest)
    raw_root = args.data_root / "RepoRT_RP" / "raw_data"
    asset_dir = args.asset_dir or args.data_root / "benchmarks" / "article-v1" / "cc"
    raw_columns = args.raw_columns or raw_root / "raw_cc_data.tsv"
    raw_gradients = args.raw_gradients or raw_root / "raw_grad_data.tsv"
    raw = read_raw_conditions(args.condition_map, raw_columns, raw_gradients, manifest.cc_id.unique())
    durations = read_durations(args.method_durations, raw.index)
    reference, resources = load_reference(args.graphormer_results, asset_dir, manifest, raw, durations)
    tables = {
        "graphormer_reference_folds": _tabulate(reference, ["seed", "fold"], calculate_metrics).merge(
            resources, on=["seed", "fold"], validate="one_to_one",
        ),
        "graphormer_reference_summary": _tabulate(reference, ["seed"], _pooled_metrics),
        "graphormer_reference_per_condition": _tabulate(
            reference, ["seed", "fold", "cc_id", "column_status"], calculate_metrics,
        ),
        "graphormer_reference_by_column_status": _tabulate(reference, ["seed", "column_status"], _pooled_metrics),
        "graphormer_reference_predictions": reference[[
            "seed", "fold", "sample_id", *KEYS, "rt", "pred_rt", "column_status",
            *(["duration_seconds"] if durations is not None else []),
        ]],
    }

    if frame is not None:
        if protocol["smoke_rows_per_condition"] is not None or protocol["model"]["max_epochs"] != 250:
            raise ValueError("Use a full-budget, full-cohort CC run for a Graphormer-RT comparison")
        if (
            not resources.checkpoint_verified.all()
            or not resources.max_epochs.eq(protocol["model"]["max_epochs"]).all()
            or not resources.early_stopping_patience.eq(protocol["architecture"]["early_stopping_patience"]).all()
        ):
            raise ValueError("Graphormer-RT training budget is unverified or differs from ChromaGRT")
        sources = {
            "manifest": args.manifest, "condition_map": args.condition_map,
            "raw_columns": raw_columns, "raw_gradients": raw_gradients,
            "method_durations": args.method_durations,
        }
        for field, source in sources.items():
            if (digest_file(source) if source else None) != protocol["sha256"][field]:
                raise ValueError(f"Graphormer-RT comparison source differs for {field}")
        for fold, report in split_reports.items():
            for split in SPLIT_FILES:
                if digest_file(split_path(asset_dir, fold, split)) != report[split]["sha256"]:
                    raise ValueError(f"Graphormer-RT comparison inputs differ in fold {fold} {split}")
        paired = []
        for (variant, seed), group in frame.groupby(["variant", "seed"]):
            baseline = reference.loc[reference.fold.isin(group.fold)]
            pairs = _paired(group, baseline, ["fold"])
            paired.append(pairs.assign(variant=variant, seed=seed, graphormer_seed=int(baseline.seed.iloc[0])))
        paired = pd.concat(paired, ignore_index=True)
        by = ["variant", "seed", "graphormer_seed"]
        tables["graphormer_deltas_per_seed"] = _tabulate(paired, by, _delta_metrics)
        tables["graphormer_deltas_per_condition"] = _tabulate(paired, [*by, "fold", "cc_id"], _delta_metrics)
    return tables


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true", help="Include results covering fewer than all CC folds")
    parser.add_argument("--graphormer-results", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--asset-dir", type=Path)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_DIR / "cc_10fold.tsv")
    parser.add_argument("--condition-map", type=Path, default=DEFAULT_MANIFEST_DIR / "cc_id_to_dir_id.tsv")
    parser.add_argument("--raw-columns", type=Path)
    parser.add_argument("--raw-gradients", type=Path)
    parser.add_argument("--method-durations", type=Path)
    args = parser.parse_args(argv)
    if args.results is None and args.graphormer_results is None:
        parser.error("Provide --results, --graphormer-results, or both")

    tables = {}
    frame = protocol = split_reports = None
    if args.results is not None:
        frame, jobs, protocol, split_reports = read_runs(args.results)
        fold_counts = frame.groupby(["variant", "seed"]).fold.nunique()
        if not args.allow_partial and fold_counts.ne(protocol["n_folds"]).any():
            raise ValueError("Some variant/seed combinations have incomplete test folds; use --allow-partial to inspect them")
        tables.update(_model_tables(frame, jobs))
    if args.graphormer_results is not None:
        tables.update(_reference_tables(args, frame, protocol, split_reports))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        destination = args.output / f"{name}.tsv"
        table.to_csv(destination, sep="\t", index=False)
        print(destination)


if __name__ == "__main__":
    main()
