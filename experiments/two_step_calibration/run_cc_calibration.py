"""Anchor calibration of CC test predictions: compute step (long tables only).

Run from the repo root:
    python -m experiments.two_step_calibration.run_cc_calibration [--folds 0 1] [--plot-dir DIR]

Writes calibration_reps.tsv, systems.tsv and metadata.json to --out-dir (default
logs/two_step_calibration/cc, overwritten on each run; metadata.json records the commit,
inputs and time). Aggregation (LaTeX tables) belongs to a separate script. All RT are in
seconds; fits run in minutes.

Graphormer-RT predictions are joined to the benchmark rows by experiments.cc_ablations, which
imports torch and the training stack. The joined predictions are cached once in
logs/two_step_calibration/cache/ (--rebuild-graphormer-cache to refresh); later runs read the
cache and need only numpy, scipy and pandas. First run / rebuild:
    uv run --no-project --with numpy --with scipy --with pandas --with matplotlib \
        --with scikit-learn --with torch --with lightning --with rdkit \
        python -m experiments.two_step_calibration.run_cc_calibration
Later runs:
    uv run --no-project --with numpy --with scipy --with pandas --with matplotlib \
        python -m experiments.two_step_calibration.run_cc_calibration

Anchors are selected by molecule_id (select_anchor_ids) and are identical across models for
both strategies: "random" (uniform) and "stratified" (equal-width bins of the observed RT,
i.e. a designed calibrant set spanning the run).

The system-level calibration (metrics, fits, run_system) is in calibration_core.py; this
script holds the CC inputs, gradient lengths, the anchor seed key and the CLI.
"""
import argparse
import datetime
import glob
import json
import re
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from experiments.two_step_calibration.calibration_core import (
    REPS_COLUMNS, SECONDS_PER_MINUTE, SYSTEMS_COLUMNS, git_state, print_sanity, run_system)
from src.benchmarks.two_step_calibration import select_anchor_ids

ALL_FOLDS = list(range(10))
CHROMAGRT_RUNS = {
    "chromagrt_standard":
        "logs/lr_reduce_5e5_standardized_d005_tanaka_cc_20260914_074934/fold_{k}/*/Results.tsv",
    "chromagrt_condition_shift":
        "logs/tanaka_block_dropout_p050_d005_cc_20260924_182143/fold_{k}/*/Results.tsv",
    # condition-shift with the reduced (Graphormer-RT-shared) metadata
    "chromagrt_condition_shift_reduced":
        "logs/cc_ablations/condition_shift_graphormer_shared/seed_42/fold_{k}/predictions.tsv",
}
GRAPHORMER_RUN = "logs/benchmarks/graphormer_rt_cc_corrected_20260923_033253"
GRAPHORMER_KEY = "graphormer_rt"
GRAPHORMER_CACHE = Path("logs/two_step_calibration/cache/graphormer_rt_cc_test.tsv")
GRAPHORMER_CACHE_COLUMNS = ["fold", "cc_id", "molecule_id", "rt", "pred_rt"]
DEFAULT_OUT_DIR = Path("logs/two_step_calibration/cc")
ALL_MODELS = [*CHROMAGRT_RUNS, GRAPHORMER_KEY]
MANIFEST = Path("fold_manifests/article-v1/cc_10fold.tsv")
CONDITION_MAP = Path("fold_manifests/article-v1/cc_id_to_dir_id.tsv")
GRADIENT_TIME_COLUMN = re.compile(r"^t \[min\]_\d+$")
# Known gradient lengths (min) used to validate the derived values: dir_id -> (cc_id, name, min).
KNOWN_GRADIENTS = {
    "0002": ("cc_70", "FEM_long", 60), "0003": ("cc_71", "IPB_Halle", 20),
    "0019": ("cc_84", "Eawag_XBridgeC18", 30), "0054": ("cc_112", "LIFE_old", 6),
    "0055": ("cc_113", "LIFE_new", 7),
}


# ---------------------------------------------------------------- loading

def load_chromagrt(model, fold):
    """Test predictions of one ChromaGRT run: columns molecule_id, rt, pred_rt."""
    paths = glob.glob(CHROMAGRT_RUNS[model].format(k=fold))
    assert len(paths) == 1, (model, fold, paths)
    return pd.read_csv(paths[0], sep="\t", dtype={"molecule_id": str})[["molecule_id", "rt", "pred_rt"]]


def build_graphormer_predictions(data_root):
    """All-fold Graphormer-RT test predictions (seconds), via experiments.cc_ablations.

    The import pulls in the training stack (torch, lightning, rdkit, scikit-learn), so it
    is only done when the cache below is missing or a rebuild is requested.
    """
    from experiments.cc_ablations.data import read_manifest, read_raw_conditions
    from experiments.cc_ablations.graphormer_reference import load_reference
    raw_root = data_root / "RepoRT_RP" / "raw_data"
    manifest = read_manifest(MANIFEST)
    raw = read_raw_conditions(CONDITION_MAP, raw_root / "raw_cc_data.tsv",
                              raw_root / "raw_grad_data.tsv", manifest.cc_id.unique())
    reference, _ = load_reference(Path(GRAPHORMER_RUN), asset_dir(data_root), manifest, raw)
    return reference[GRAPHORMER_CACHE_COLUMNS]


def load_graphormer_predictions(data_root, cache_path, rebuild=False):
    """Graphormer-RT test predictions, read from a TSV cache built once with load_reference.

    The cache (plus a sidecar JSON recording its source run and data root) lives in our own
    logs directory, so the shared experiments.cc_ablations code is used unchanged and is only
    imported when the cache is (re)built. Returns (DataFrame, description of the source).
    """
    sidecar = cache_path.with_suffix(".json")
    source = {"graphormer_run": GRAPHORMER_RUN, "data_root": str(data_root)}
    if cache_path.exists() and not rebuild:
        recorded = json.loads(sidecar.read_text()) if sidecar.exists() else {}
        if {k: recorded.get(k) for k in source} != source:
            raise ValueError(f"{cache_path} was built from {recorded or 'unknown inputs'}, not {source}; "
                             "rerun with --rebuild-graphormer-cache")
        cache = pd.read_csv(cache_path, sep="\t", dtype={"molecule_id": str, "cc_id": str})
        if list(cache.columns) != GRAPHORMER_CACHE_COLUMNS:
            raise ValueError(f"{cache_path} has columns {list(cache.columns)}; rerun with --rebuild-graphormer-cache")
        print(f"Graphormer-RT predictions read from cache {cache_path}")
        return cache, f"cache {cache_path} (built {recorded.get('built')})"
    print("Building Graphormer-RT prediction cache via experiments.cc_ablations ...", flush=True)
    predictions = build_graphormer_predictions(data_root)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(cache_path, sep="\t", index=False)
    sidecar.write_text(json.dumps({**source, "built": datetime.datetime.now().isoformat(),
                                   "git": git_state(), "rows": len(predictions)}, indent=2))
    print(f"Wrote {cache_path} ({len(predictions)} rows)")
    return predictions, f"rebuilt into {cache_path}"


def asset_dir(data_root):
    return data_root / "benchmarks" / "article-v1" / "cc"


def load_fold_predictions(fold, models, graphormer):
    """{model: DataFrame indexed by molecule_id with rt, pred_rt, dir_id, cc_id}; cc_id from split tables."""
    frames = {}
    for model in models:
        if model == GRAPHORMER_KEY:
            frame = graphormer.loc[graphormer.fold == fold, ["molecule_id", "rt", "pred_rt"]]
        else:
            frame = load_chromagrt(model, fold)
        frames[model] = frame.set_index("molecule_id")
    return frames


def check_models_agree(fold, frames):
    """Identical molecule_id sets and rt per molecule_id (atol 0.01 s) across models."""
    names = list(frames)
    reference = frames[names[0]]
    assert reference.index.is_unique, f"fold {fold}: duplicated molecule_id"
    for name in names[1:]:
        other = frames[name]
        assert set(other.index) == set(reference.index), f"fold {fold}: {name} molecule_ids differ"
        np.testing.assert_allclose(other.loc[reference.index, "rt"], reference["rt"],
                                   rtol=0, atol=0.01, err_msg=f"fold {fold}: {name} rt differs")


# ---------------------------------------------------------------- gradient lengths

def read_gradient_table(data_root, folds):
    """One row per (cc_id, dir_id): gradient_seconds = max non-null gradient time (verified in seconds)."""
    rows = []
    for fold in folds:
        path = asset_dir(data_root) / "chromagrt_splits" / f"fold_{fold}" / "test_data.tsv"
        header = pd.read_csv(path, sep="\t", nrows=0).columns
        time_columns = [c for c in header if GRADIENT_TIME_COLUMN.match(c)]
        frame = pd.read_csv(path, sep="\t", usecols=["cc_id", "molecule_id", *time_columns],
                            dtype={"molecule_id": str})
        frame["dir_id"] = frame["molecule_id"].str.slice(0, 4)
        frame["gradient_seconds"] = frame[time_columns].max(axis=1)
        rows.append(frame.groupby(["cc_id", "dir_id"], as_index=False)["gradient_seconds"].max())
    return pd.concat(rows).groupby(["cc_id", "dir_id"], as_index=False)["gradient_seconds"].max()


def validate_gradients(gradients):
    """Compare derived gradient_seconds with the known lengths (minutes * 60)."""
    table = []
    for dir_id, (cc_id, name, minutes) in KNOWN_GRADIENTS.items():
        match = gradients[(gradients.dir_id == dir_id) & (gradients.cc_id == cc_id)]
        derived = float(match.gradient_seconds.iloc[0]) if len(match) else float("nan")
        table.append({"dir_id": dir_id, "cc_id": cc_id, "name": name, "known_min": minutes,
                      "derived_seconds": derived, "ok": bool(derived == minutes * SECONDS_PER_MINUTE)})
    return table


# ---------------------------------------------------------------- main loop

def cc_anchor_ids(fold, system_rows, dir_id, rep, n_anchor, strategy):
    """Anchors for one CC system; the seed key `cc|fold|dir_id|rep` fixes the draw."""
    return select_anchor_ids(system_rows.index.to_numpy(), n_anchor, f"cc|{fold}|{dir_id}|{rep}",
                             strategy, observed_rt=system_rows["rt"].to_numpy())


def run_fold(fold, models, graphormer, gradients, args):
    frames = load_fold_predictions(fold, models, graphormer)
    check_models_agree(fold, frames)
    ids = pd.DataFrame({"molecule_id": next(iter(frames.values())).index})
    ids["dir_id"] = ids["molecule_id"].str.slice(0, 4)
    cc_by_dir = gradients.drop_duplicates("dir_id").set_index("dir_id")
    gradient_by_dir = cc_by_dir["gradient_seconds"]
    rep_rows, system_rows_out = [], []
    anchor_ids_for = partial(cc_anchor_ids, fold)
    for dir_id, group in ids.groupby("dir_id", sort=True):
        by_model = {model: frame.loc[group["molecule_id"]] for model, frame in frames.items()}
        cc_id = cc_by_dir.loc[dir_id, "cc_id"] if dir_id in cc_by_dir.index else ""
        gradient = float(gradient_by_dir.get(dir_id, np.nan))
        if np.isnan(gradient):
            print(f"WARNING: no gradient length for dir_id {dir_id} (fold {fold})")
        reps, systems = run_system(fold, cc_id, dir_id, by_model, gradient, args, anchor_ids_for)
        rep_rows += reps
        system_rows_out += systems
    return rep_rows, system_rows_out


# ---------------------------------------------------------------- reporting

def input_paths(models, folds, data_root):
    paths = {m: CHROMAGRT_RUNS[m] for m in models if m in CHROMAGRT_RUNS}
    if GRAPHORMER_KEY in models:
        paths[GRAPHORMER_KEY] = GRAPHORMER_RUN
    return paths


def write_metadata(out_dir, args, models, gradient_validation, start, end, reps, systems,
                   graphormer_source=None):
    metadata = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "git": git_state(), "input_paths": input_paths(models, args.folds, args.data_root),
        "graphormer_source": graphormer_source,
        "data_root": str(args.data_root), "asset_dir": str(asset_dir(args.data_root)),
        "gradient_validation": gradient_validation,
        "start_time": start.isoformat(), "end_time": end.isoformat(),
        "runtime_seconds": (end - start).total_seconds(),
        "package_versions": {"numpy": np.__version__, "scipy": scipy.__version__,
                             "pandas": pd.__version__, "python": sys.version.split()[0]},
        "columns": {"calibration_reps.tsv": list(reps.columns), "systems.tsv": list(systems.columns)},
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", nargs="+", type=int, default=ALL_FOLDS)
    parser.add_argument("--n-anchors", nargs="+", type=int, default=[5, 10, 15, 20, 30, 50])
    parser.add_argument("--strategies", nargs="+", choices=["random", "stratified"],
                        default=["random", "stratified"])
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--n-eval-min", type=int, default=5)
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=ALL_MODELS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="output directory; existing outputs are overwritten (default: %(default)s)")
    parser.add_argument("--plot-dir", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=Path("data_final"))
    parser.add_argument("--graphormer-cache", type=Path, default=GRAPHORMER_CACHE,
                        help="TSV cache of the joined Graphormer-RT predictions (default: %(default)s)")
    parser.add_argument("--rebuild-graphormer-cache", action="store_true",
                        help="rebuild the cache via experiments.cc_ablations (needs torch, lightning, rdkit)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    start = datetime.datetime.now()
    clock = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.plot_dir:
        args.plot_dir.mkdir(parents=True, exist_ok=True)

    gradients = read_gradient_table(args.data_root, ALL_FOLDS)  # all folds: validation systems may lie elsewhere
    gradient_validation = validate_gradients(gradients)
    print("Gradient-length validation:", *[
        f"\n  {r['dir_id']} {r['name']}: {r['derived_seconds']} s (expected {r['known_min'] * 60}) "
        f"{'OK' if r['ok'] else 'MISMATCH'}" for r in gradient_validation])
    graphormer, graphormer_source = None, None
    if GRAPHORMER_KEY in args.models:
        graphormer, graphormer_source = load_graphormer_predictions(
            args.data_root, args.graphormer_cache, args.rebuild_graphormer_cache)

    rep_rows, system_rows = [], []
    for fold in args.folds:
        reps, systems = run_fold(fold, args.models, graphormer, gradients, args)
        rep_rows += reps
        system_rows += systems
        print(f"fold {fold} done ({time.time() - clock:.0f} s)", flush=True)

    reps = pd.DataFrame(rep_rows)[REPS_COLUMNS]
    systems = pd.DataFrame(system_rows)[SYSTEMS_COLUMNS]
    reps.to_csv(args.out_dir / "calibration_reps.tsv", sep="\t", index=False)
    systems.to_csv(args.out_dir / "systems.tsv", sep="\t", index=False)
    write_metadata(args.out_dir, args, args.models, gradient_validation, start,
                   datetime.datetime.now(), reps, systems, graphormer_source)
    print_sanity(reps)
    print(f"\nWrote {args.out_dir} (skipped rows: {(reps.status == 'skipped').sum()} of {len(reps)})")


if __name__ == "__main__":
    main()
