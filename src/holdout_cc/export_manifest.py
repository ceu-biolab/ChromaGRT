"""Publish the frozen post-0392 CC cohort and its portable inference inputs."""

import argparse
import csv
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pandas as pd

from experiments.cc_ablations.data import digest_file
from experiments.cc_ablations.metrics import calculate_metrics
from experiments.cc_ablations.run import write_json
from src.holdout_cc import kfold
from src.holdout_cc.release import COUNTS, FIELDS, VERSION, ZIP_NAME, read_test, tsv

ASSETS = (
    "test.tsv", "test_descriptors.tsv", "graph_manifest.csv", "report_rp.csv",
    "post_cutoff_raw_cc.tsv", "post_cutoff_raw_grad.tsv", "RP_metadata.pickle",
    "condition_tanaka.tsv", "decisions.tsv", "directories.tsv", "equivalence.tsv",
    "curation_summary.json", "documentary_corrections.json", "fork_early_elution_audit.tsv",
    "Report_rt_data_filtered_by_20.tsv", "Report_upfiltering.tsv",
)


def verify_cohort(assets, protocol):
    for name in ASSETS:
        if digest_file(assets / name) != protocol["artifacts_sha256"][name]:
            raise ValueError(f"Frozen asset changed: {name}")
    return read_test(assets)


def verify_results(results, assets, test, release):
    settings = kfold.read_json(results / "protocol.json")
    if settings["assets"]["sha256"] != digest_file(assets / "protocol.json"):
        raise ValueError("The archived runs used a different asset snapshot")
    checkpoint_manifest = {}
    metrics = []
    overlaps = []
    schema = None
    for fold in kfold.FOLDS:
        directory = results / f"fold_{fold}"
        receipt = kfold.read_json(directory / "registered.json")
        if receipt["fold"] != fold:
            raise ValueError(f"Registration belongs to the wrong fold: {directory}")
        train = kfold.verify_file(receipt["splits"]["train"])
        columns = list(tsv(train, nrows=0).columns)
        if schema is not None and columns != schema:
            raise ValueError(f"Fold {fold} uses a different training schema")
        schema = columns
        cohort = kfold.fold_test(test, receipt)
        overlaps.append(cohort[["sample_id", "molecule_seen"]].assign(fold=fold))
        for model in kfold.MODELS:
            scored = kfold.checked_prediction(directory, model, cohort)
            retained = scored.loc[scored.population.eq("retained")]
            metrics.append({"model": model, "fold": fold, **calculate_metrics(retained)})
        graph_meta = kfold.verify_file(receipt["artifacts"]["graphormer_rt"]["RP_metadata.pickle"])
        target = release / "data" / "graphormer_metadata" / f"fold_{fold}.pickle"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(graph_meta, target)
        checkpoint_manifest[str(fold)] = {
            "splits_sha256": {name: record["sha256"] for name, record in receipt["splits"].items()},
            "models": {
                model: {name: record["sha256"] for name, record in records.items() if name != "RP_metadata.pickle"}
                for model, records in receipt["artifacts"].items()
            },
            "graphormer_metadata": target.relative_to(release).as_posix(),
        }
    with (release / "data" / "train_schema.tsv").open("w", newline="") as handle:
        csv.writer(handle, delimiter="\t", lineterminator="\n").writerow(schema)
    pd.concat(overlaps)[["sample_id", "fold", "molecule_seen"]].to_csv(
        release / "data" / "molecule_seen_by_fold.tsv", sep="\t", index=False,
    )
    write_json(release / "checkpoint_manifest.json", checkpoint_manifest)

    archived = tsv(results / "summaries" / "all_folds" / "model_summary.tsv").query(
        "classification == 'main' and cohort == 'retained'"
    ).set_index("model").sort_index()
    calculated = pd.DataFrame(metrics).groupby("model").agg(
        n_folds=("fold", "size"),
        **{f"{name}_{stat}": (name, stat) for name in kfold.METRICS for stat in ("mean", "std")},
    )
    pd.testing.assert_frame_equal(calculated, archived[calculated.columns])
    calculated.to_csv(release / "retained_metrics.tsv", sep="\t")


def stage_release(assets, results, manifest, release):
    protocol = kfold.read_json(assets / "protocol.json")
    if protocol["condition_cutoff"] != 392:
        raise ValueError("Expected the post-0392 archive")
    test = verify_cohort(assets, protocol)
    manifest.mkdir()
    test[FIELDS].sort_values("sample_id").to_csv(manifest / "holdout.tsv", sep="\t", index=False)
    test[["cc_id", "dir_id"]].drop_duplicates().sort_values(["cc_id", "dir_id"]).to_csv(
        manifest / "cc_id_to_dir_id.tsv", sep="\t", index=False,
    )
    write_json(manifest / "metadata.json", {
        "dataset_version": VERSION,
        "reference_benchmark": "article-v1",
        "scenario": "cc",
        "directory_cutoff": "0392",
        "repo_rt_revisions": protocol["repo_rt_revisions"],
        "curation_code_revision": protocol["fork_commit"],
        "checkpoint_folds": list(kfold.FOLDS),
        "partition_policy": "Every observation is held out from every checkpoint training and validation partition.",
        "populations": {
            name: dict(zip(("observations", "conditions", "directories"), count, strict=True))
            for name, count in COUNTS.items()
        },
        "source_snapshot_sha256": digest_file(assets / "protocol.json"),
        "files_sha256": {p.name: digest_file(p) for p in sorted(manifest.iterdir())},
        "data_archive": ZIP_NAME,
    })
    release.mkdir()
    shutil.copytree(manifest, release / "manifest")
    dataset = release / "data"
    dataset.mkdir()
    for name in ASSETS:
        shutil.copyfile(assets / name, dataset / name)
    verify_results(results, assets, test, release)
    provenance = {
        "snapshot_sha256": digest_file(assets / "protocol.json"),
        "repo_rt_revisions": protocol["repo_rt_revisions"],
        "curation_code_revision": protocol["fork_commit"],
        "source_files": {
            key: {"name": Path(entry["path"]).name, "sha256": entry["sha256"]}
            for key, entry in protocol["files"].items()
        },
    }
    write_json(release / "provenance.json", provenance)
    shutil.copyfile(Path(__file__).with_name("release_README.md"), release / "README.md")
    write_json(release / "checksums.json", {
        p.relative_to(release).as_posix(): digest_file(p) for p in sorted(release.rglob("*")) if p.is_file()
    })


def pack_release(release, archive):
    with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=9) as output:
        for path in sorted(release.rglob("*")):
            if path.is_file():
                entry = ZipInfo(path.relative_to(release.parent).as_posix())
                entry.external_attr = 0o100644 << 16
                output.writestr(entry, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("logs/independent_cc_assets_v1"))
    parser.add_argument("--results", type=Path, default=Path("logs/independent_cc_results_10fold"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("fold_manifests") / VERSION)
    parser.add_argument("--zip", type=Path, default=Path("dist") / ZIP_NAME)
    args = parser.parse_args(argv)
    args.manifest_dir.parent.mkdir(parents=True, exist_ok=True)
    args.zip.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=args.manifest_dir.parent) as staged_manifest,
        TemporaryDirectory(dir=args.zip.parent) as staged_archive,
    ):
        manifest = Path(staged_manifest) / "manifest"
        release = Path(staged_archive) / VERSION
        archive = Path(staged_archive) / ZIP_NAME
        stage_release(args.assets, args.results, manifest, release)
        pack_release(release, archive)
        if args.manifest_dir.exists():
            existing = {p.name: digest_file(p) for p in args.manifest_dir.iterdir()}
            if existing != {p.name: digest_file(p) for p in manifest.iterdir()}:
                raise FileExistsError(f"Choose a fresh manifest directory: {args.manifest_dir}")
        if args.zip.exists() and digest_file(args.zip) != digest_file(archive):
            raise FileExistsError(f"Choose a fresh ZIP destination: {args.zip}")
        if not args.manifest_dir.exists():
            manifest.rename(args.manifest_dir)
        if not args.zip.exists():
            archive.rename(args.zip)
    print(f"Verified 40 prediction files and released {args.manifest_dir} and {args.zip}")


if __name__ == "__main__":
    main()
