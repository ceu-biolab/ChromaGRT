"""Anchor calibration of the 10-fold test predictions (CC, random, BM): compute step (long tables only).

Run from the repo root, in the chromagrt conda env (Python 3.11, numpy 2.4.0, scipy 1.17.0,
pandas 3.0.0; other versions can flip borderline fits):
    conda run -n chromagrt python -m experiments.two_step_calibration.run_kfold_calibration \
        [--scenario {cc,random,bm_scaffold,all}] [--folds 0 1] [--plot-dir DIR]
Equivalent pinned uv command (add the torch stack below to build a Graphormer-RT cache):
    uv run --no-project --python 3.11 --with numpy==2.4.0 --with scipy==1.17.0 --with pandas==3.0.0 \
        --with matplotlib==3.10.0 python -m experiments.two_step_calibration.run_kfold_calibration

Each scenario (default: all, run in turn) has its own fold manifest, asset folder, ChromaGRT runs
and Graphormer-RT run (SCENARIOS). Writes calibration_reps.tsv, systems.tsv and metadata.json to
<out-root>/<scenario> (default logs/two_step_calibration/<scenario>, overwritten on each run;
metadata.json records the scenario, commit, inputs and time). Aggregation (LaTeX tables) belongs to
a separate script. All RT are in seconds; fits run in minutes.

Graphormer-RT predictions are joined to the benchmark rows by experiments.cc_ablations
(load_reference) for CC and by graphormer_predictions.py for random and BM, whose manifests that
CC-only reader rejects. Both import torch and the training stack. The joined predictions are
cached once per scenario in <cache-dir>/graphormer_rt_<scenario>_test.tsv
(--rebuild-graphormer-cache to refresh); later runs read the cache and need only numpy, scipy
and pandas. The conda env has the training stack; with
uv, a first run or rebuild also needs --with scikit-learn==1.8.0 --with torch==2.10.0
--with lightning==2.6.0 --with rdkit==2025.9.6.

Anchors are selected by molecule_id (select_anchor_ids) with the seed key scenario|fold|dir|rep
and are identical across models for both strategies: "random" (uniform) and "stratified"
(equal-width bins of the observed RT, i.e. a designed calibrant set spanning the run).

The system-level calibration (metrics, fits, run_system) is in calibration_core.py; this
script holds the scenario inputs, gradient lengths, the anchor seed key and the CLI.
"""
import argparse
import datetime
import glob
import json
import re
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from experiments.two_step_calibration.calibration_core import (
    REPS_COLUMNS, SECONDS_PER_MINUTE, SYSTEMS_COLUMNS, check_models_agree, git_state,
    gradient_seconds_by_dir, print_sanity, run_system)
from src.benchmarks.two_step_calibration import select_anchor_ids

ALL_FOLDS = list(range(10))
# Per scenario: fold manifest, asset folder (under <data-root>/benchmarks/article-v1), ChromaGRT test
# predictions per model (glob with {k} = fold) and the Graphormer-RT run.
SCENARIOS = {
    "cc": {
        "manifest": Path("fold_manifests/article-v1/cc_10fold.tsv"),
        "asset_name": "cc",
        "chromagrt_runs": {
            "chromagrt_standard":
                "logs/lr_reduce_5e5_standardized_d005_tanaka_cc_20260914_074934/fold_{k}/*/Results.tsv",
            "chromagrt_condition_shift":
                "logs/tanaka_block_dropout_p050_d005_cc_20260924_182143/fold_{k}/*/Results.tsv",
            "chromagrt_condition_shift_reduced":
                "logs/cc_ablations/condition_shift_graphormer_shared/seed_42/fold_{k}/predictions.tsv",
        },
        "graphormer_run": "logs/benchmarks/graphormer_rt_cc_corrected_20260923_033253",
    },
    "random": {
        "manifest": Path("fold_manifests/article-v1/random_10fold.tsv"),
        "asset_name": "random",
        "chromagrt_runs": {
            "chromagrt_standard":
                "logs/lr_reduce_5e5_standardized_d005_tanaka_random_20260914_074830/fold_{k}/*/Results.tsv",
            "chromagrt_condition_shift":
                "logs/tanaka_p050_d005_random_20260926_103342/fold_{k}/*/Results.tsv",
            "chromagrt_condition_shift_reduced":
                "logs/random_condition_shift_graphormer_shared/condition_shift_graphormer_shared/seed_42/"
                "fold_{k}/predictions.tsv",
        },
        "graphormer_run": "logs/benchmarks/graphormer_rt_random_corrected_20260921_174732",
    },
    "bm_scaffold": {
        "manifest": Path("fold_manifests/article-v1/bm_scaffold_10fold.tsv"),
        "asset_name": "bm_scaffold",
        "chromagrt_runs": {
            "chromagrt_standard":
                "logs/lr_reduce_5e5_standardized_d005_tanaka_bm_20260914_080610/fold_{k}/*/Results.tsv",
            "chromagrt_condition_shift":
                "logs/tanaka_p050_d005_bm_20260926_103331/fold_{k}/*/Results.tsv",
            "chromagrt_condition_shift_reduced":
                "logs/bm_scaffold_condition_shift_graphormer_shared/condition_shift_graphormer_shared/seed_42/"
                "fold_{k}/predictions.tsv",
        },
        "graphormer_run": "logs/benchmarks/graphormer_rt_bm_corrected_20260922_132731",
    },
}
GRAPHORMER_KEY = "graphormer_rt"
GRAPHORMER_CACHE_COLUMNS = ["fold", "cc_id", "molecule_id", "rt", "pred_rt"]
DEFAULT_OUT_ROOT = Path("logs/two_step_calibration")  # outputs go to <out-root>/<scenario>
DEFAULT_CACHE_DIR = DEFAULT_OUT_ROOT / "cache"  # graphormer_rt_<scenario>_test.tsv
ALL_MODELS = [*SCENARIOS["cc"]["chromagrt_runs"], GRAPHORMER_KEY]
assert all(list(s["chromagrt_runs"]) == ALL_MODELS[:-1] for s in SCENARIOS.values())
CONDITION_MAP = Path("fold_manifests/article-v1/cc_id_to_dir_id.tsv")
GRADIENT_TIME_COLUMN = re.compile(r"^t \[min\]_\d+$")
# Known gradient lengths (min) used to validate the derived values: dir_id -> (cc_id, name, min).
KNOWN_GRADIENTS = {
    "0002": ("cc_70", "FEM_long", 60), "0003": ("cc_71", "IPB_Halle", 20),
    "0019": ("cc_84", "Eawag_XBridgeC18", 30), "0054": ("cc_112", "LIFE_old", 6),
    "0055": ("cc_113", "LIFE_new", 7),
}


# ---------------------------------------------------------------- loading

def load_chromagrt(scenario, model, fold):
    """Test predictions of one ChromaGRT run: columns molecule_id, rt, pred_rt."""
    paths = glob.glob(SCENARIOS[scenario]["chromagrt_runs"][model].format(k=fold))
    assert len(paths) == 1, (scenario, model, fold, paths)
    return pd.read_csv(paths[0], sep="\t", dtype={"molecule_id": str})[["molecule_id", "rt", "pred_rt"]]


def build_graphormer_predictions(scenario, data_root):
    """All-fold Graphormer-RT test predictions (seconds), joined to the split rows of each fold.

    CC uses the shared experiments.cc_ablations.load_reference; random and BM use the local
    graphormer_predictions.load_predictions, which accepts their manifests (see that module).
    The import pulls in the training stack (torch, lightning, rdkit, scikit-learn), so it
    is only done when the cache below is missing or a rebuild is requested.
    """
    if scenario != "cc":
        from experiments.two_step_calibration.graphormer_predictions import load_predictions
        reference = load_predictions(
            scenario, Path(SCENARIOS[scenario]["graphormer_run"]), asset_dir(scenario, data_root),
            SCENARIOS[scenario]["manifest"])
        return reference[GRAPHORMER_CACHE_COLUMNS]
    from experiments.cc_ablations.data import read_manifest, read_raw_conditions
    from experiments.cc_ablations.graphormer_reference import load_reference
    raw_root = data_root / "RepoRT_RP" / "raw_data"
    manifest = read_manifest(SCENARIOS[scenario]["manifest"])
    raw = read_raw_conditions(CONDITION_MAP, raw_root / "raw_cc_data.tsv",
                              raw_root / "raw_grad_data.tsv", manifest.cc_id.unique())
    reference, _ = load_reference(Path(SCENARIOS[scenario]["graphormer_run"]),
                                  asset_dir(scenario, data_root), manifest, raw)
    return reference[GRAPHORMER_CACHE_COLUMNS]


def graphormer_cache_path(scenario, cache_dir):
    return cache_dir / f"graphormer_rt_{scenario}_test.tsv"


def load_graphormer_predictions(scenario, data_root, cache_path, rebuild=False):
    """Graphormer-RT test predictions, read from a TSV cache built once with load_reference.

    The cache (plus a sidecar JSON recording its source run and data root) lives in our own
    logs directory, so the shared experiments.cc_ablations code is used unchanged and is only
    imported when the cache is (re)built. Returns (DataFrame, description of the source).
    """
    sidecar = cache_path.with_suffix(".json")
    source = {"graphormer_run": SCENARIOS[scenario]["graphormer_run"], "data_root": str(data_root)}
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
    predictions = build_graphormer_predictions(scenario, data_root)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(cache_path, sep="\t", index=False)
    sidecar.write_text(json.dumps({**source, "built": datetime.datetime.now().isoformat(),
                                   "git": git_state(), "rows": len(predictions)}, indent=2))
    print(f"Wrote {cache_path} ({len(predictions)} rows)")
    return predictions, f"rebuilt into {cache_path}"


def asset_dir(scenario, data_root):
    return data_root / "benchmarks" / "article-v1" / SCENARIOS[scenario]["asset_name"]


def load_fold_predictions(scenario, fold, models, graphormer):
    """{model: DataFrame indexed by molecule_id with rt, pred_rt, dir_id, cc_id}; cc_id from split tables."""
    frames = {}
    for model in models:
        if model == GRAPHORMER_KEY:
            frame = graphormer.loc[graphormer.fold == fold, ["molecule_id", "rt", "pred_rt"]]
        else:
            frame = load_chromagrt(scenario, model, fold)
        frames[model] = frame.set_index("molecule_id")
    return frames


# ---------------------------------------------------------------- gradient lengths

def read_gradient_table(scenario, data_root, folds):
    """One row per (cc_id, dir_id): gradient_seconds = max non-null gradient time (verified in seconds)."""
    rows = []
    for fold in folds:
        path = asset_dir(scenario, data_root) / "chromagrt_splits" / f"fold_{fold}" / "test_data.tsv"
        header = pd.read_csv(path, sep="\t", nrows=0).columns
        time_columns = [c for c in header if GRADIENT_TIME_COLUMN.match(c)]
        frame = pd.read_csv(path, sep="\t", usecols=["cc_id", "molecule_id", *time_columns],
                            dtype={"molecule_id": str})
        frame["dir_id"] = frame["molecule_id"].str.slice(0, 4)
        rows.append(gradient_seconds_by_dir(frame, time_columns, by=["cc_id", "dir_id"]))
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

def kfold_anchor_ids(scenario, fold, system_rows, dir_id, rep, n_anchor, strategy):
    """Anchors for one system; the seed key `scenario|fold|dir_id|rep` fixes the draw (`cc|...` for CC)."""
    return select_anchor_ids(system_rows.index.to_numpy(), n_anchor, f"{scenario}|{fold}|{dir_id}|{rep}",
                             strategy, observed_rt=system_rows["rt"].to_numpy())


def run_fold(scenario, fold, models, graphormer, gradients, args):
    frames = load_fold_predictions(scenario, fold, models, graphormer)
    check_models_agree(fold, frames)
    ids = pd.DataFrame({"molecule_id": next(iter(frames.values())).index})
    ids["dir_id"] = ids["molecule_id"].str.slice(0, 4)
    cc_by_dir = gradients.drop_duplicates("dir_id").set_index("dir_id")
    gradient_by_dir = cc_by_dir["gradient_seconds"]
    rep_rows, system_rows_out = [], []
    anchor_ids_for = partial(kfold_anchor_ids, scenario, fold)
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

def input_paths(scenario, models):
    runs = SCENARIOS[scenario]["chromagrt_runs"]
    paths = {m: runs[m] for m in models if m in runs}
    if GRAPHORMER_KEY in models:
        paths[GRAPHORMER_KEY] = SCENARIOS[scenario]["graphormer_run"]
    return paths


def write_metadata(scenario, out_dir, args, models, gradient_validation, start, end, reps, systems,
                   graphormer_source=None):
    metadata = {
        "scenario": scenario,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "git": git_state(), "input_paths": input_paths(scenario, models),
        "manifest": str(SCENARIOS[scenario]["manifest"]),
        "graphormer_source": graphormer_source,
        "data_root": str(args.data_root), "asset_dir": str(asset_dir(scenario, args.data_root)),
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
    parser.add_argument("--scenario", choices=[*SCENARIOS, "all"], default="all",
                        help="validation scenario to calibrate; 'all' runs each in turn (default: %(default)s)")
    parser.add_argument("--folds", nargs="+", type=int, default=ALL_FOLDS)
    parser.add_argument("--n-anchors", nargs="+", type=int, default=[5, 10, 15, 20, 30, 50])
    parser.add_argument("--strategies", nargs="+", choices=["random", "stratified"],
                        default=["random", "stratified"])
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--n-eval-min", type=int, default=5)
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=ALL_MODELS)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT,
                        help="outputs go to <out-root>/<scenario>, overwriting existing ones (default: %(default)s)")
    parser.add_argument("--plot-dir", type=Path, default=None, help="plots go to <plot-dir>/<scenario>")
    parser.add_argument("--data-root", type=Path, default=Path("data_final"))
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR,
                        help="folder of the Graphormer-RT caches graphormer_rt_<scenario>_test.tsv "
                             "(default: %(default)s)")
    parser.add_argument("--rebuild-graphormer-cache", action="store_true",
                        help="rebuild the cache via experiments.cc_ablations (needs torch, lightning, rdkit)")
    return parser.parse_args(argv)


def run_scenario(scenario, args):
    """Calibrate every fold of one scenario and write <out-root>/<scenario>."""
    print(f"\n=== scenario {scenario}", flush=True)
    start = datetime.datetime.now()
    clock = time.time()
    out_dir = args.out_root / scenario
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = args.plot_dir / scenario if args.plot_dir else None
    if plot_dir:
        plot_dir.mkdir(parents=True, exist_ok=True)
    run_args = argparse.Namespace(**{**vars(args), "plot_dir": plot_dir})  # run_system reads args.plot_dir

    # all folds: validation systems may lie elsewhere
    gradients = read_gradient_table(scenario, args.data_root, ALL_FOLDS)
    gradient_validation = validate_gradients(gradients)
    print("Gradient-length validation:", *[
        f"\n  {r['dir_id']} {r['name']}: {r['derived_seconds']} s (expected {r['known_min'] * 60}) "
        f"{'OK' if r['ok'] else 'MISMATCH'}" for r in gradient_validation])
    graphormer, graphormer_source = None, None
    if GRAPHORMER_KEY in args.models:
        graphormer, graphormer_source = load_graphormer_predictions(
            scenario, args.data_root, graphormer_cache_path(scenario, args.cache_dir),
            args.rebuild_graphormer_cache)

    rep_rows, system_rows = [], []
    for fold in args.folds:
        reps, systems = run_fold(scenario, fold, args.models, graphormer, gradients, run_args)
        rep_rows += reps
        system_rows += systems
        print(f"{scenario} fold {fold} done ({time.time() - clock:.0f} s)", flush=True)

    reps = pd.DataFrame(rep_rows)[REPS_COLUMNS]
    systems = pd.DataFrame(system_rows)[SYSTEMS_COLUMNS]
    reps.to_csv(out_dir / "calibration_reps.tsv", sep="\t", index=False)
    systems.to_csv(out_dir / "systems.tsv", sep="\t", index=False)
    write_metadata(scenario, out_dir, args, args.models, gradient_validation, start,
                   datetime.datetime.now(), reps, systems, graphormer_source)
    print_sanity(reps)
    print(f"\nWrote {out_dir} (skipped rows: {(reps.status == 'skipped').sum()} of {len(reps)})")


def main(argv=None):
    args = parse_args(argv)
    for scenario in (list(SCENARIOS) if args.scenario == "all" else [args.scenario]):
        run_scenario(scenario, args)


if __name__ == "__main__":
    main()
