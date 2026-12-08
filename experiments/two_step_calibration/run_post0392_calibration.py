"""Anchor calibration of the post-0392 hold-out cohort: compute step (long tables only).

Run from the repo root, in the chromagrt conda env:
    conda run -n chromagrt python -m experiments.two_step_calibration.run_post0392_calibration
or with the equivalent pinned uv environment:
    uv run --no-project --python 3.11 --with numpy==2.4.0 --with scipy==1.17.0 --with pandas==3.0.0 \
        --with matplotlib==3.10.0 python -m experiments.two_step_calibration.run_post0392_calibration

Reads the predictions behind Table R3.9b (10 CC checkpoints x 4 models, curated cohort:
decision == "main", population == "retained") and writes calibration_reps.tsv, systems.tsv and
metadata.json to --out-dir, in the same format as run_kfold_calibration.py. Nothing is retrained.

The `fold` column holds the checkpoint index: every checkpoint scores the same systems. The anchor
seed key `post0392|dir_id|rep` has no fold, so all checkpoints and models share the same anchors.
The system-level calibration is in calibration_core.py. All RT are in seconds; fits run in minutes.
"""
import argparse
import datetime
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from experiments.two_step_calibration.calibration_core import (
    REPS_COLUMNS, SYSTEMS_COLUMNS, check_models_agree, git_state, gradient_seconds_by_dir,
    print_sanity, run_system)
from src.benchmarks.two_step_calibration import select_anchor_ids

RESULTS_ROOT = Path("logs/independent_cc_results_10fold")
ASSETS = Path("logs/independent_cc_assets_v1/test.tsv")
DEFAULT_OUT_DIR = Path("logs/two_step_calibration/post0392")
MODEL_FILES = {  # CC model key -> prediction file stem of the independent_cc results
    "chromagrt_standard": "standard",
    "chromagrt_condition_shift": "condition_shift",
    "chromagrt_condition_shift_reduced": "condition_shift_graphormer_shared",
    "graphormer_rt": "graphormer_rt",
}
ALL_MODELS = list(MODEL_FILES)
ALL_CHECKPOINTS = list(range(10))
EXPECTED_ROWS, EXPECTED_DIRS = 6977, 40
R39B_UNCALIBRATED_MAE = {  # Table R3.9b, mean over the ten checkpoints (s)
    "chromagrt_standard": 152.14, "chromagrt_condition_shift": 132.29,
    "chromagrt_condition_shift_reduced": 111.97, "graphormer_rt": 144.22}
GRADIENT_TIME_COLUMN = re.compile(r"^t \[min\]_\d+$")


# ---------------------------------------------------------------- loading

def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_checkpoint_predictions(checkpoint, models):
    """{model: frame indexed by molecule_id with rt, pred_rt, dir_id, cc_id}; sha256 verified."""
    frames = {}
    for model in models:
        stem = RESULTS_ROOT / f"fold_{checkpoint}" / MODEL_FILES[model]
        path = Path(f"{stem}.predictions.tsv")
        recorded = json.loads(Path(f"{stem}.completed.json").read_text())["predictions_sha256"]
        assert sha256_of(path) == recorded, f"{path}: sha256 differs from {stem}.completed.json"
        table = pd.read_csv(path, sep="\t", dtype={"molecule_id": str, "dir_id": str, "cc_id": str})
        retained = table[(table.decision == "main") & (table.population == "retained")]
        frames[model] = retained.set_index("molecule_id")[["rt", "pred_rt", "dir_id", "cc_id"]]
    return frames


def read_post0392_gradients():
    """gradient_seconds per dir_id: max of the `t [min]_N` columns (seconds despite the name)."""
    header = pd.read_csv(ASSETS, sep="\t", nrows=0).columns
    time_columns = [c for c in header if GRADIENT_TIME_COLUMN.match(c)]
    frame = pd.read_csv(ASSETS, sep="\t", usecols=["molecule_id", *time_columns], dtype={"molecule_id": str})
    frame["dir_id"] = frame["molecule_id"].str.slice(0, 4)
    return gradient_seconds_by_dir(frame, time_columns).set_index("dir_id")["gradient_seconds"]


# ---------------------------------------------------------------- main loop

def post0392_anchor_ids(system_rows, dir_id, rep, n_anchor, strategy):
    """Anchors for one system; the seed key `post0392|dir_id|rep` has no checkpoint or model."""
    return select_anchor_ids(system_rows.index.to_numpy(), n_anchor, f"post0392|{dir_id}|{rep}",
                             strategy, observed_rt=system_rows["rt"].to_numpy())


def run_checkpoint(checkpoint, models, gradients, args, reference_ids=None):
    """Rows for one checkpoint (stored in the `fold` column). Returns (reps, systems, molecule_ids)."""
    frames = load_checkpoint_predictions(checkpoint, models)
    check_models_agree(checkpoint, frames)
    first = next(iter(frames.values()))
    assert len(first) == EXPECTED_ROWS and first.dir_id.nunique() == EXPECTED_DIRS, (
        f"checkpoint {checkpoint}: {len(first)} rows, {first.dir_id.nunique()} dir_ids")
    if reference_ids is not None:
        assert set(first.index) == reference_ids, f"checkpoint {checkpoint}: rows differ from the first checkpoint"
    rep_rows, system_rows_out = [], []
    for dir_id, group in first.groupby("dir_id", sort=True):
        assert group.cc_id.nunique() == 1, f"dir_id {dir_id}: several cc_id"
        by_model = {model: frame.loc[group.index] for model, frame in frames.items()}
        gradient = float(gradients.get(dir_id, np.nan))
        if np.isnan(gradient):
            print(f"WARNING: no gradient length for dir_id {dir_id}")
        reps, systems = run_system(checkpoint, group.cc_id.iloc[0], dir_id, by_model, gradient, args,
                                   post0392_anchor_ids)
        rep_rows += reps
        system_rows_out += systems
    return rep_rows, system_rows_out, set(first.index)


# ---------------------------------------------------------------- reporting

def check_r39b(systems, models, checkpoints):
    """Uncalibrated MAE on all rows (row-weighted, mean over checkpoints) must match Table R3.9b."""
    print("\nUncalibrated MAE on all rows vs Table R3.9b (s)")
    for model in models:
        rows = systems[systems.model == model]
        per_checkpoint = rows.groupby("fold").apply(
            lambda g: (g.n_rows * g.raw_MAE).sum() / g.n_rows.sum(), include_groups=False)
        value = per_checkpoint.mean()
        print(f"  {model:36s} {value:7.2f}  (R3.9b {R39B_UNCALIBRATED_MAE[model]:.2f})")
        if list(checkpoints) == ALL_CHECKPOINTS:
            assert abs(value - R39B_UNCALIBRATED_MAE[model]) <= 0.01, f"{model} does not reproduce R3.9b"


def write_metadata(out_dir, args, gradients, start, end, reps, systems, row_count, dir_count):
    registered = {k: json.loads((RESULTS_ROOT / f"fold_{k}" / "registered.json").read_text())["artifacts"]
                  for k in args.checkpoints}
    prediction_sha256 = {
        f"fold_{k}/{model}": json.loads(
            (RESULTS_ROOT / f"fold_{k}" / f"{MODEL_FILES[model]}.completed.json").read_text())["predictions_sha256"]
        for k in args.checkpoints for model in args.models}
    metadata = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "note": "the `fold` column of the tables is the checkpoint index (all checkpoints score the same systems)",
        "git": git_state(), "results_root": str(RESULTS_ROOT), "assets": str(ASSETS),
        "assets_sha256": sha256_of(ASSETS), "model_files": MODEL_FILES,
        "prediction_sha256": prediction_sha256, "registered_artifacts": registered,
        "rows": row_count, "dir_ids": dir_count,
        "gradient_summary": {"min": float(gradients.min()), "max": float(gradients.max()),
                             "n_dirs": int(len(gradients))},
        "start_time": start.isoformat(), "end_time": end.isoformat(),
        "runtime_seconds": (end - start).total_seconds(),
        "package_versions": {"numpy": np.__version__, "scipy": scipy.__version__,
                             "pandas": pd.__version__, "python": sys.version.split()[0]},
        "columns": {"calibration_reps.tsv": list(reps.columns), "systems.tsv": list(systems.columns)},
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", nargs="+", type=int, default=ALL_CHECKPOINTS)
    parser.add_argument("--n-anchors", nargs="+", type=int, default=[15])
    parser.add_argument("--strategies", nargs="+", choices=["random", "stratified"], default=["random"])
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--n-eval-min", type=int, default=5)
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=ALL_MODELS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="output directory; existing outputs are overwritten (default: %(default)s)")
    parser.add_argument("--plot-dir", type=Path, default=None, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    start, clock = datetime.datetime.now(), time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gradients = read_post0392_gradients()
    rep_rows, system_rows, reference_ids = [], [], None
    for checkpoint in args.checkpoints:
        reps, systems, ids = run_checkpoint(checkpoint, args.models, gradients, args, reference_ids)
        reference_ids = ids if reference_ids is None else reference_ids
        rep_rows += reps
        system_rows += systems
        print(f"checkpoint {checkpoint} done ({time.time() - clock:.0f} s)", flush=True)

    reps = pd.DataFrame(rep_rows)[REPS_COLUMNS]
    systems = pd.DataFrame(system_rows)[SYSTEMS_COLUMNS]
    reps.to_csv(args.out_dir / "calibration_reps.tsv", sep="\t", index=False)
    systems.to_csv(args.out_dir / "systems.tsv", sep="\t", index=False)
    dir_ids = systems.dir_id.nunique()
    write_metadata(args.out_dir, args, gradients[sorted(systems.dir_id.unique())], start,
                   datetime.datetime.now(), reps, systems, len(reference_ids), dir_ids)
    check_r39b(systems, args.models, args.checkpoints)
    for n_anchor in args.n_anchors:
        print_sanity(reps, n_anchor)
    print(f"\nWrote {args.out_dir} (skipped rows: {(reps.status == 'skipped').sum()} of {len(reps)})")


if __name__ == "__main__":
    main()
