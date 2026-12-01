"""Freeze a post-0392 evaluation cohort without fitting a model."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import pickle
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from rdkit import Chem

from experiments.cc_ablations.data import digest_file, read_manifest, read_raw_conditions, validate_fold
from src.benchmarks.graphormer_rt.data.build_fold_specific_metadata import (
    _apply_physical_imputation, _fit_training_means, _metadata_positions,
)
from src.benchmarks.graphormer_rt.data.build_report_rp_inputs import (
    METADATA_HEADER, _load_column_properties, _metadata_for_method,
)
from src.benchmarks.shared_folds.asset_generation import _graphormer_rt_gradient_block, _scale_gradient_times
from src.training.RepoRT.tanaka_parameters import normalize_column_key, parse_dir_ids
from src.training.model_backends.chromagrt_dataset import TANAKA_COLUMNS, TANAKA_MISSING_COLUMNS, get_condition_columns

CUTOFF = 392
SOURCE = Path("/home/abraham/projects/TFG_Yixi_report_all_rp")
ARTICLE = Path("data_final")
MANIFESTS = Path("fold_manifests/article-v1")
RELEASE = Path("data/report_all_dir_ids/kfold_curated_tanaka_20261007")
FORK_POLICY = Path("experiments/report_all_dir_ids")
PHYSICAL = ("column.length", "column.id", "column.particle.size", "column.temperature", "column.flowrate")
IDENTITY = ("column.name", "column.usp.code", *PHYSICAL, "column.t0")


def tsv(path, **kwargs):
    return pd.read_csv(path, sep="\t", **kwargs)


def directories(frame):
    return frame.molecule_id.str.extract(r"^(\d{4})_", expand=False)


def indexed(path):
    return tsv(path, dtype={"dir_id": str}).set_index("dir_id", verify_integrity=True)


def gradient(row):
    slots = [i for i in range(18) if pd.notna(row.get(f"t [min]_{i}"))]
    return np.asarray([[row[f"t [min]_{i}"], row[f"B [%]_{i}"], row[f"flow rate [ml/min]_{i}"]]
                       for i in slots], dtype=float).reshape(-1, 3)


def same_value(a, b):
    try:
        return bool(np.isclose(float(a), float(b), rtol=1e-5, atol=1e-6))
    except (TypeError, ValueError):
        return normalize_column_key(a) == normalize_column_key(b)


def equivalent(a, b, columns, gradients):
    """Return exact/possible matches, treating absent physical fields as unknown."""
    left, right = columns.loc[a], columns.loc[b]
    lg, rg = gradient(gradients.loc[a]), gradient(gradients.loc[b])
    if not len(lg) or lg.shape != rg.shape or not np.allclose(lg[:, :2], rg[:, :2], atol=1e-3, rtol=1e-6):
        return None
    common_flow = np.isfinite(lg[:, 2]) & np.isfinite(rg[:, 2]) & (lg[:, 2] > 0) & (rg[:, 2] > 0)
    if not np.allclose(lg[common_flow, 2], rg[common_flow, 2], atol=1e-5, rtol=1e-5):
        return None
    fields = [name for name in columns if name.startswith(("eluent.A.", "eluent.B.")) and not name.endswith(".unit")]
    fields += list(IDENTITY)
    uncertain = False
    for name in fields:
        x, y = left[name], right[name]
        missing = pd.isna(x) or pd.isna(y) or (name in {"column.t0", "eluent.A.pH", "eluent.B.pH"} and (x == 0 or y == 0))
        if missing:
            uncertain |= not ((pd.isna(x) and pd.isna(y)) or (pd.notna(x) and pd.notna(y) and x == y))
        elif not same_value(x, y):
            if name == "column.name":
                uncertain = True
            else:
                return None
    return "possible" if uncertain else "exact"


def graph_metadata(directory, cc, grad, condition, means, properties):
    by_id, by_column = properties
    values, _ = _metadata_for_method(directory, cc, grad, by_id, by_column, "zero")
    values[11:19] = _graphormer_rt_gradient_block(grad)
    physical = _apply_physical_imputation(condition.to_frame().T, means).iloc[0]
    for field, position in _metadata_positions({"1": METADATA_HEADER}).items():
        values[position] = float(physical[field])
    for column, field in zip(TANAKA_COLUMNS, ("kPB", "alphaCH2", "alphaT/O", "alphaC/P", "alphaB/P", "alphaB/P.1"), strict=True):
        values[METADATA_HEADER.index(field)] = float(condition[column])
    t1, t2, t3, b3 = map(float, (values[13], values[15], values[17], values[18]))
    if t1 == t2 or ((t3 != 0 or b3 != 0) and t3 in (t1, t2)):
        raise ValueError("Graphormer-RT has a zero gradient-slope denominator")
    return values


def snapshot(source, article, out):
    base = source / RELEASE
    original = article / "benchmarks/article-v1/cc"
    split_dir = original / "chromagrt_splits/fold_0"
    fork = base / "expanded"
    files = {
        "curated": base / "complete_dataset.tsv", "cohorts": base / "observation_cohorts.tsv",
        "mapping": base / "condition_directory_map.tsv", "provenance": base / "dataset_provenance.json",
        "corrections": base / "documentary_corrections.json", "curation": fork / "curation_summary.json",
        "raw_rt": fork / "raw_data/raw_rt_data.tsv", "raw_cc": fork / "raw_data/raw_cc_data.tsv",
        "raw_grad": fork / "raw_data/raw_grad_data.tsv",
        "cc": fork / "preprocessed_data/preprocessed_cc_data.tsv",
        "grad": fork / "preprocessed_data/preprocessed_gradient_data.tsv",
        "descriptors": base / "molecular_descriptors.tsv",
        "early": fork / "processed_data/report_files/dropped_for_non_retained.tsv",
        "duplicates": fork / "processed_data/report_files/doublets.tsv",
        "averaged": fork / "processed_data/report_files/treated_doublets.tsv",
        "dropped_duplicates": fork / "processed_data/report_files/dropped_doublets.tsv",
        "tanaka": source / FORK_POLICY / "corrections/curated_tanaka_20261007/condition_tanaka.tsv",
        "train": split_dir / "train_data.tsv", "valid": split_dir / "val_data.tsv",
        "original_descriptors": article / "complete_moldesc.tsv",
        "original_map": MANIFESTS / "cc_id_to_dir_id.tsv",
        "original_manifest": MANIFESTS / "cc_10fold.tsv",
        "original_raw_cc": article / "RepoRT_RP/raw_data/raw_cc_data.tsv",
        "original_raw_grad": article / "RepoRT_RP/raw_data/raw_grad_data.tsv",
        "original_graph_manifest": original / "graphormer_rt_manifests/fold_0_graphormer_rt_manifest.csv",
        "original_graph_csv": original / "graphormer_rt_fold_data/fold_0/report_rp.csv",
        "original_graph_metadata": original / "graphormer_rt_fold_data/fold_0/RP_metadata.pickle",
        "graph_column_properties": article / "benchmarks/graphormer_rt/column_properties_from_upstream_sample.tsv",
        "temporal_audit": source / RELEASE.parent / "temporal_curation_20261009/curation_t0.tsv",
    }
    reports = ["Report_rt_data_filtered_by_20.tsv", "Report_upfiltering.tsv"]
    files.update({name: fork / "processed_data/report_files" / name for name in reports})
    hashes = {label: {"path": str(path.resolve()), "sha256": digest_file(path)} for label, path in files.items()}
    provenance = json.loads(files["provenance"].read_text())
    full_mapping = tsv(files["mapping"])
    mapping = full_mapping.dropna(subset=["stable_cc_id"]).set_index("stable_cc_id", verify_integrity=True)
    members = mapping.dir_ids.map(parse_dir_ids)
    original_map = tsv(files["original_map"], dtype={"dir_id": str})
    old_ids = set(original_map.dir_id)
    manifest = read_manifest(files["original_manifest"])
    raw_original = read_raw_conditions(files["original_map"], files["original_raw_cc"], files["original_raw_grad"], manifest.cc_id.unique())
    validate_fold(original, manifest, 0, raw_original, splits=("train", "valid"))
    train, valid = (tsv(files[label]) for label in ("train", "valid"))
    old_schema = get_condition_columns(train)
    for split in (train, valid):
        if not directories(split).astype(int).le(CUTOFF).all():
            raise ValueError("Post-cutoff observation in original fit split")
    full = tsv(files["curated"])
    raw_rt = tsv(files["raw_rt"], dtype={"dir_id": str}, usecols=["molecule_id", "dir_id"])
    raw_ids = raw_rt.set_index("molecule_id", verify_integrity=True).dir_id
    full["dir_id"] = full.molecule_id.map(raw_ids)
    if not full.dir_id.eq(directories(full)).all():
        raise ValueError("Original RT directory disagrees with molecule ID")
    imported = full[full.dir_id.astype(int).gt(CUTOFF)].copy()
    declared = tsv(files["cohorts"])
    if set(imported.molecule_id) != set(declared.loc[declared.cohort.ne("original"), "molecule_id"]):
        raise ValueError("The fork's cohort manifest disagrees with the post-cutoff observations")
    if len(imported) != provenance["n_added"] or not imported.molecule_id.is_unique:
        raise ValueError("Unexpected curated membership")
    novel_ids = set(imported.dir_id)
    group_ids = set(imported.cc_id)
    for cc_id in group_ids:
        ids = set(members.loc[cc_id])
        if any(int(d) <= CUTOFF for d in ids) or not set(imported.loc[imported.cc_id.eq(cc_id), "dir_id"]).issubset(ids):
            raise ValueError(f"Mixed or inconsistent source group {cc_id}")

    # The curated duplicate audit lists contributing observations before averaging.
    duplicates = tsv(files["duplicates"])
    duplicates["dir_id"] = duplicates.molecule_id.map(raw_ids)
    if duplicates.dir_id.isna().any():
        raise ValueError("Untraceable duplicate input")
    mixed = duplicates.groupby(["cc_id", "smiles.std"]).dir_id.agg(
        lambda ids: ids.astype(int).le(CUTOFF).any() and ids.astype(int).gt(CUTOFF).any()
    )
    if mixed.any():
        raise ValueError("Curated duplicate inputs mix old and new directories")
    if imported.duplicated(["cc_id", "smiles.std"]).any():
        raise ValueError("Duplicate observations remain in the curated cohort")

    columns, gradients = indexed(files["cc"]), indexed(files["grad"])
    raw_cc, raw_grad = indexed(files["raw_cc"]), indexed(files["raw_grad"])
    for original_label, expanded in (("original_raw_cc", raw_cc), ("original_raw_grad", raw_grad)):
        old = indexed(files[original_label])
        pd.testing.assert_frame_equal(old, expanded.loc[old.index, old.columns], check_dtype=False)
    for directory in novel_ids:
        times = raw_grad.loc[directory].filter(regex=r"^t \[min\]_")
        np.testing.assert_allclose(gradients.loc[directory, times.index].astype(float),
                                   times.astype(float) * 60, equal_nan=True)
    tanaka = tsv(files["tanaka"]).set_index("cc_id")
    means, _ = _fit_training_means(train)
    by_id, by_column = _load_column_properties(files["graph_column_properties"])
    graph = {"1": METADATA_HEADER}
    audit = []
    class_order = {"auxiliary": 1, "uncertain": 2, "main": 0}
    statuses = {}
    for cc_id, rows in imported.groupby("cc_id"):
        expected = tanaka.loc[cc_id]
        values, flags = list(TANAKA_COLUMNS), list(TANAKA_MISSING_COLUMNS)
        np.testing.assert_allclose(rows[values], np.tile(expected[values].fillna(0).astype(float), (len(rows), 1)))
        np.testing.assert_array_equal(rows[flags], np.tile(expected[flags].astype(int), (len(rows), 1)))
        for directory in members[cc_id]:
            curve = gradient(gradients.loc[directory])
            matches = [(old, result) for old in sorted(old_ids)
                       if (result := equivalent(directory, old, columns, gradients))]
            status, reason = "main", "no original method match"
            if matches:
                status = "auxiliary" if any(level == "exact" for _, level in matches) else "uncertain"
                reason = "equivalent original method" if status == "auxiliary" else "possible original equivalent"
            if directory == "0437":
                status, reason = "uncertain", "gradient reconstruction not confirmed in the source study"
            elif not 0 < len(curve) <= 11 or not np.isfinite(curve[:, :2]).all() or (np.diff(curve[:, 0]) < 0).any():
                status, reason = "uncertain", "invalid or unsupported gradient"
            elif any(np.any(pd.to_numeric(gradients.loc[directory].filter(regex=rf"^{phase} \[%\]_"), errors="coerce").fillna(0) > 0)
                     for phase in ("C", "D")):
                status, reason = "uncertain", "uses mobile phase C or D"
            try:
                graph[directory] = graph_metadata(directory, columns.loc[directory],
                                                  _scale_gradient_times(gradients.loc[directory], 1 / 60),
                                                  rows.iloc[0], means, (by_id, by_column))
            except ValueError as exc:
                status, reason = "uncertain", str(exc)
            audit.append({"dir_id": directory, "cc_id": cc_id, "class": status, "reason": reason,
                          "matches": ",".join(f"{old}:{level}" for old, level in matches)})
            statuses[cc_id] = max(status, statuses.get(cc_id, "main"), key=class_order.get)

    # Groups already deduplicated by the fork stay intact. Quarantine ambiguous
    # cross-group matches rather than average targets a second time.
    by_dir = {d: cc for cc in group_ids for d in members[cc]}
    unresolved = set()
    for a, b in combinations(sorted(by_dir), 2):
        if by_dir[a] != by_dir[b] and equivalent(a, b, columns, gradients):
            unresolved.update((by_dir[a], by_dir[b]))
    for entry in audit:
        cc_id = entry["cc_id"]
        if cc_id in unresolved:
            statuses[cc_id] = "uncertain"
            entry.update({"class": "uncertain", "reason": "possible equivalent in another curated new group"})

    imported["classification"] = imported.cc_id.map(statuses)
    imported["population"] = "retained"
    original_overlap = set(train["inchi.std"])
    imported["molecule_seen"] = imported["inchi.std"].isin(original_overlap)
    descriptors = tsv(files["original_descriptors"]).set_index("inchi", verify_integrity=True)
    extra = tsv(files["descriptors"]).set_index("inchi", verify_integrity=True)
    descriptors = pd.concat([descriptors, extra.loc[~extra.index.isin(descriptors.index)]])
    available = descriptors.dropna(subset=["mono_iso_mass", "xlogp"]).index

    early = tsv(files["early"])
    early["dir_id"] = early.molecule_id.map(raw_ids)
    remap = mapping.reset_index().set_index("cc_id").stable_cc_id
    early["cc_id"] = early.cc_id.map(remap)
    early = early[early.dir_id.isin(novel_ids) & early.cc_id.isin(group_ids)].copy()
    metadata = imported.drop_duplicates("cc_id").set_index("cc_id")
    early = early.drop(columns=early.columns.intersection(old_schema)).join(metadata[old_schema], on="cc_id")
    early["classification"] = early.cc_id.map(statuses)
    early["population"] = "early"
    early["molecule_seen"] = early["inchi.std"].isin(original_overlap)
    candidates = pd.concat([imported, early], ignore_index=True)
    molecules = {smiles: Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
                 for smiles in candidates["smiles.std"].unique()}
    candidates["compatibility"] = np.select(
        [~candidates["inchi.std"].isin(available),
         candidates["smiles.std"].map(lambda smiles: molecules[smiles] is None or molecules[smiles].GetNumAtoms() + 1 > 256),
         ~np.isfinite(candidates.rt) | candidates.rt.le(0)],
        ["missing descriptors", "invalid or oversized molecule", "invalid RT"], default="compatible",
    )
    candidates["decision"] = np.where(candidates.compatibility.eq("compatible"), candidates.classification, "uncertain")
    test = candidates[candidates.decision.isin(["main", "auxiliary"])].copy()
    test["sample_id"] = "external:" + test.molecule_id
    test["split"] = "test"
    # Preserve exactly the original input vector and its column order.
    fields = [column for column in train if column in {"cc_id", "molecule_id", "name", "formula", "rt", "max_rt", "mean_rt", "smiles.std", "inchi.std", *old_schema}]
    test = test[[*fields, "dir_id", "sample_id", "split", "decision", "population", "molecule_seen"]]
    if not test.sample_id.is_unique or test.duplicated(["dir_id", "smiles.std"]).any():
        raise ValueError("Graphormer prediction keys are ambiguous")
    if not set(test.loc[test.decision.eq("main"), "cc_id"]).isdisjoint(manifest.cc_id):
        raise ValueError("Original condition in the main cohort")

    inventory = raw_rt.loc[raw_rt.dir_id.astype(int).gt(CUTOFF)].groupby("dir_id").size().rename("source_raw")
    trace = inventory.to_frame().join(pd.DataFrame(audit).set_index("dir_id"), how="left")
    for name, frame in (("imported", imported), ("main", test.query("decision == 'main' and population == 'retained'")),
                        ("auxiliary", test.query("decision == 'auxiliary' and population == 'retained'")),
                        ("early_available", early), ("early_evaluable", test.query("population == 'early'"))):
        trace[name] = frame.groupby("dir_id").size().reindex(trace.index, fill_value=0)
    for label in ("averaged", "dropped_duplicates", "early"):
        counts = directories(tsv(files[label])).value_counts()
        trace[f"fork_{label}"] = counts.reindex(trace.index, fill_value=0)
    curation = json.loads(files["curation"].read_text())
    trace["fork_manual_exclusion"] = trace.index.isin(curation["manual_exclusions"])
    trace["class"] = trace.cc_id.map(statuses).fillna("excluded_in_fork")
    trace["incompatible_observations"] = candidates.loc[candidates.compatibility.ne("compatible")].groupby("dir_id").size().reindex(trace.index, fill_value=0)
    raw_condition_by_dir = full_mapping.assign(dir_id=full_mapping.dir_ids.map(parse_dir_ids)).explode("dir_id").set_index("dir_id").cc_id
    trace["fork_condition_id"] = trace.index.map(raw_condition_by_dir)
    for label in reports:
        failed_cc = set(tsv(files[label]).cc_id)
        trace[f"fork_{Path(label).stem}"] = trace.fork_condition_id.isin(failed_cc)

    imported.to_csv(out / "fork_retained.tsv", sep="\t", index=False)
    candidates.to_csv(out / "decisions.tsv", sep="\t", index=False)
    test.to_csv(out / "test.tsv", sep="\t", index=False)
    trace.to_csv(out / "directories.tsv", sep="\t")
    pd.DataFrame(audit).to_csv(out / "equivalence.tsv", sep="\t", index=False)
    post_ids = trace.index
    raw_cc.loc[raw_cc.index.intersection(post_ids)].to_csv(out / "post_cutoff_raw_cc.tsv", sep="\t")
    raw_grad.loc[raw_grad.index.intersection(post_ids)].to_csv(out / "post_cutoff_raw_grad.tsv", sep="\t")
    tsv(files["temporal_audit"]).query("cc_id in @group_ids").to_csv(out / "fork_early_elution_audit.tsv", sep="\t", index=False)
    # Descriptors for original observations are authoritative even on molecular overlap.
    descriptors.loc[descriptors.index.isin(test["inchi.std"])].to_csv(out / "test_descriptors.tsv", sep="\t")
    test[["dir_id", "smiles.std", "rt"]].assign(rt=test.rt / 60).to_csv(out / "report_rp.csv", index=False, header=False)
    pd.DataFrame({"sample_id": test.sample_id, "row_index": range(len(test)), "method_id": test.dir_id,
                  "smiles": test["smiles.std"], "rt": test.rt / 60, "split": "test"}).to_csv(out / "graph_manifest.csv", index=False)
    with (out / "RP_metadata.pickle").open("wb") as handle:
        pickle.dump({key: graph[key] for key in ["1", *sorted(set(test.dir_id))]}, handle, protocol=4)
    graph_fit = pd.read_csv(files["original_graph_manifest"], dtype={"method_id": str})
    graph_fit = graph_fit[graph_fit.split.isin(["train", "valid"])].copy()
    for split, rows in (("train", train), ("valid", valid)):
        joined = rows.merge(graph_fit[graph_fit.split.eq(split)], on="sample_id", suffixes=("", "_graph"), validate="one_to_one")
        if (len(joined) != len(rows) or len(joined) != graph_fit.split.eq(split).sum()
            or not joined.row_index.eq(joined.row_index_graph).all()
            or not joined["smiles.std"].eq(joined.smiles).all()
            or not np.allclose(joined.rt, joined.rt_graph * 60, rtol=0, atol=0.002)):
            raise ValueError("Original Graphormer training manifest differs from original ChromaGRT")
    csv = pd.read_csv(files["original_graph_csv"], header=None, names=["method_id", "smiles", "rt"], dtype={"method_id": str})
    csv = csv.iloc[graph_fit.row_index].reset_index(drop=True)
    pd.testing.assert_frame_equal(csv, graph_fit[list(csv.columns)].reset_index(drop=True))
    graph_fit["row_index"] = range(len(graph_fit))
    graph_fit.to_csv(out / "graph_fit_manifest.csv", index=False)
    csv.to_csv(out / "graph_fit.csv", index=False, header=False)
    with files["original_graph_metadata"].open("rb") as handle:
        original_graph = pickle.load(handle)
    fit_metadata = {key: original_graph[key] for key in ["1", *sorted(set(graph_fit.method_id))]}
    _metadata_positions(fit_metadata)
    with (out / "graph_fit_metadata.pickle").open("wb") as handle:
        pickle.dump(fit_metadata, handle, protocol=4)
    for label in ("corrections", "curation", "provenance", "tanaka", *reports):
        (out / files[label].name).write_bytes(files[label].read_bytes())
    record = {
        "files": hashes,
        "artifacts_sha256": {path.name: digest_file(path) for path in sorted(out.iterdir())},
        "fork_commit": subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip(),
        "repo_rt_revisions": {key: provenance[key] for key in ("original_source_revision", "new_source_revision")},
        "fold": 0, "chromagrt_seed": 42, "graphormer_seed": 23,
        "condition_cutoff": CUTOFF,
        "nonretained_policy": "published upstream filter already applied by the fork; sensitivity uses saved records",
        "independence": {
            "scope": "independent of the verified article fit partitions, conditional on method equivalence audit",
            "original_cohort_max_dir": int(directories(manifest).astype(int).max()),
            "design_exposure": "article documents a manual quality review of post-cutoff directories; undocumented exposure cannot be ruled out",
        },
        "counts": test.groupby(["decision", "population"]).agg(
            observations=("sample_id", "size"), conditions=("cc_id", "nunique"), directories=("dir_id", "nunique"),
        ).reset_index().to_dict("records"),
        "imported_observations": len(imported), "imported_directories": len(novel_ids), "imported_conditions": len(group_ids),
    }
    (out / "protocol.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--article", type=Path, default=ARTICLE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(args.source.resolve()):
        raise FileExistsError(f"Choose a fresh output outside the source project: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "snapshot"
        stage.mkdir()
        result = snapshot(args.source, args.article, stage)
        stage.rename(args.output)
    print(json.dumps(result["counts"], indent=2))


if __name__ == "__main__":
    main()
