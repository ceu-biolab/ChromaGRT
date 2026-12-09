"""Read and validate the portable RepoRT hold-out data release."""

import json
from pathlib import PurePosixPath
import shutil
from zipfile import ZipFile

import pandas as pd

from experiments.cc_ablations.data import digest_file

VERSION = "holdout-post-0392-v1"
ZIP_NAME = "chromagrt_holdout_post_0392_v1.zip"
FIELDS = ["sample_id", "cc_id", "dir_id", "molecule_id", "inchi.std", "split", "population"]
COUNTS = {"retained": (6977, 38, 40), "early": (969, 12, 13)}
FOLDS = tuple(range(10))


def tsv(path, **kwargs):
    return pd.read_csv(path, sep="\t", **kwargs)


def read_test(assets):
    test = tsv(assets / "test.tsv", dtype={"dir_id": str})
    if (
        test[FIELDS].isna().any().any() or not test.sample_id.is_unique
        or set(test.split) != {"test"} or set(test.decision) != {"main"}
        or set(test.population) != set(COUNTS) or (test.dir_id.astype(int) <= 392).any()
    ):
        raise ValueError("Unexpected post-0392 cohort")
    for population, rows in test.groupby("population"):
        if (len(rows), rows.cc_id.nunique(), rows.dir_id.nunique()) != COUNTS[population]:
            raise ValueError(f"Unexpected {population} cohort counts")

    graph = pd.read_csv(assets / "graph_manifest.csv", dtype={"method_id": str})
    graph_csv = pd.read_csv(
        assets / "report_rp.csv", header=None, names=["method_id", "smiles", "rt"],
        dtype={"method_id": str},
    )
    pd.testing.assert_frame_equal(graph[graph_csv.columns], graph_csv)
    pd.testing.assert_frame_equal(
        graph[["sample_id", "row_index", "method_id", "smiles", "rt", "split"]],
        pd.DataFrame({
            "sample_id": test.sample_id, "row_index": test.index, "method_id": test.dir_id,
            "smiles": test["smiles.std"], "rt": test.rt / 60, "split": test.split,
        }),
    )
    return test


def member_path(name):
    path = PurePosixPath(name)
    if path.is_absolute() or "\\" in name or path.as_posix() != name or ".." in path.parts or not path.parts:
        raise ValueError(f"Invalid release path: {name}")
    return path


def extract(archive, directory):
    with ZipFile(archive) as source:
        entries = source.namelist()
        if len(set(entries)) != len(entries):
            raise ValueError("Duplicate files in the hold-out ZIP")
        for entry in source.infolist():
            path = member_path(entry.filename)
            if path.parts[0] != VERSION or len(path.parts) < 2:
                raise ValueError(f"Expected a {VERSION} ZIP")
            target = directory.joinpath(*path.parts[1:])
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(entry) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)


def verify(directory):
    index = directory / "checksums.json"
    hashes = json.loads(index.read_text())
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    if actual != set(hashes) | {index.name} or index.name in hashes:
        raise ValueError("The release file inventory differs from checksums.json")
    for name, digest in hashes.items():
        path = directory.joinpath(*member_path(name).parts)
        if path.is_symlink() or digest_file(path) != digest:
            raise ValueError(f"Release file changed: {name}")


def load_cohort(directory):
    test = read_test(directory / "data")
    manifest = tsv(directory / "manifest/holdout.tsv", dtype={"dir_id": str})
    ordered = test[FIELDS].sort_values("sample_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(manifest, ordered)
    columns = ["cc_id", "dir_id"]
    mapping = tsv(directory / "manifest/cc_id_to_dir_id.tsv", dtype={"dir_id": str})
    expected = manifest[columns].drop_duplicates().sort_values(columns).reset_index(drop=True)
    pd.testing.assert_frame_equal(mapping, expected)
    overlap = tsv(directory / "data/molecule_seen_by_fold.tsv", dtype={"molecule_seen": "boolean"})
    overlap = overlap.pivot(index="sample_id", columns="fold", values="molecule_seen")
    if set(overlap.columns) != set(FOLDS) or set(overlap.index) != set(test.sample_id) or overlap.isna().any().any():
        raise ValueError("Molecular-overlap labels must cover every sample and fold")
    return test, overlap.reindex(test.sample_id).astype(bool)
