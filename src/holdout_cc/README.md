# Post-0392 RepoRT hold-out evaluation

The portable release contains 6,977 retained retention-time (RT) observations
from 38 chromatographic conditions and 40 RepoRT directories. The 969
additional early-eluting observations are used for sensitivity analysis.
Each checkpoint from the ten original article-v1 CC folds evaluates the
same cohort.

## Evaluate the published ZIP

Run the following commands from the repository root. Set the checkpoint
directories to the locations of the original model artifacts.

```bash
conda activate chromagrt
RELEASE=dist/chromagrt_holdout_post_0392_v1.zip
RESULTS=logs/holdout-post-0392-v1
CHROMA_CHECKPOINTS=logs/cc_ablations
GRAPH_CHECKPOINTS=logs/benchmarks/graphormer_rt_cc_corrected_20260923_033253

python -m src.holdout_cc.kfold prepare --release "$RELEASE" --results "$RESULTS" \
  --chroma-checkpoints "$CHROMA_CHECKPOINTS" --graph-checkpoints "$GRAPH_CHECKPOINTS" &&
python -m src.holdout_cc.kfold infer --release "$RELEASE" --results "$RESULTS" \
  --chroma-checkpoints "$CHROMA_CHECKPOINTS" --graph-checkpoints "$GRAPH_CHECKPOINTS" &&
python -m src.holdout_cc.kfold aggregate --release "$RELEASE" --results "$RESULTS"
```

Preparation verifies the ZIP and extracts it into the results directory. It
registers the checkpoints by fold and checks them against the hashes
published in the release. ChromaGRT uses
`<variant>/seed_42/fold_N/` under its checkpoint root, with the original
`fit.json`, `run.json`, `preprocessing.joblib` and selected checkpoint.
Graphormer-RT uses `fold_N/checkpoint_best.pt` under its own checkpoint root.
Inference requires the Graphormer-RT Conda environment
`Yixi_tfg_graphortmer_oficial` by default. Change it with `--graph-env`
consistently across phases when needed.

Pass `--folds 0` to each phase for a single-fold check. Completed predictions
can be reused when resuming the same evaluation. Aggregation requires the
ZIP and the result files. It writes tables under `$RESULTS/summaries/`,
with the primary cohort, early-elution sensitivity and molecular-overlap
results kept distinguishable. The ZIP supplies the fold-specific overlap
labels, so the evaluation does not read the original training tables.

## Export the release from the archived evaluation

Maintainers can regenerate the public manifest and ZIP using the archived
snapshot, prediction records and original training tables:

```bash
python -m src.holdout_cc.export_manifest \
  --assets logs/independent_cc_assets_v1 \
  --results logs/independent_cc_results_10fold
```

The exporter verifies the 40 prediction files, checks fold-specific overlap
labels and recalculates the retained-cohort metrics. It writes the manifest
under `fold_manifests/holdout-post-0392-v1/` and the ZIP under `dist/`.
Re-exporting the same inputs produces the same files.
