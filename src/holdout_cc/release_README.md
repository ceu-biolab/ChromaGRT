# Post-0392 RepoRT hold-out data

The release contains 6,977 retained RT observations from 38 chromatographic
conditions and 40 RepoRT directories. The 969 observations marked `early`
extend the retained cohort for the early-elution sensitivity analysis. Every
checkpoint from the ten original article-v1 CC folds evaluates the same
hold-out observations.

- `manifest/holdout.tsv` identifies each observation and its population.
  Filter `population=retained` for the primary comparison.
- `manifest/cc_id_to_dir_id.tsv` maps curated condition IDs to source
  directories. Read `dir_id` as text to preserve leading zeroes.
- `data/test.tsv` holds the ChromaGRT observations, raw feature vectors and
  targets in seconds. Use `data/test_descriptors.tsv` and the training
  schema header in `data/train_schema.tsv` with the original checkpoint's
  fitted input and target preprocessing. The reduced-metadata variant also
  uses `data/post_cutoff_raw_grad.tsv`, with raw gradient times in minutes.
  The fold-specific molecular-overlap labels are in
  `data/molecule_seen_by_fold.tsv`.
- `data/report_rp.csv` and `data/graph_manifest.csv` provide the Graphormer-RT
  test inputs in minutes. Use the corresponding
  `data/graphormer_metadata/fold_N.pickle` for each checkpoint. The base
  `data/RP_metadata.pickle` and the raw method TSVs support metadata
  reconstruction.
- `data/decisions.tsv`, `data/directories.tsv` and the remaining audit files
  document the curation. `provenance.json` records source revisions and hashes.
- `checkpoint_manifest.json` identifies the original split and model
  artifacts by SHA-256. Obtain the four models' original checkpoints and fitted preprocessors
  separately.
- `retained_metrics.tsv` gives the checked reference metrics. The evaluation
  functions are in `src.holdout_cc.run` in the ChromaGRT repository.
  `checksums.json` records the SHA-256 of every other file in the release.

## Run the evaluation

From the ChromaGRT repository root, activate the `chromagrt` environment and
set `ZIP` to the downloaded archive. Set the model directories to the
locations of the original checkpoint artifacts.

```bash
python -m src.holdout_cc.kfold prepare --release "$ZIP" --results "$RESULTS" \
  --chroma-checkpoints "$CHROMA_CHECKPOINTS" --graph-checkpoints "$GRAPH_CHECKPOINTS"
python -m src.holdout_cc.kfold infer --release "$ZIP" --results "$RESULTS" \
  --chroma-checkpoints "$CHROMA_CHECKPOINTS" --graph-checkpoints "$GRAPH_CHECKPOINTS"
python -m src.holdout_cc.kfold aggregate --release "$ZIP" --results "$RESULTS"
```

ChromaGRT expects the original `<variant>/seed_42/fold_N/` directories
containing the selected checkpoint, `fit.json`, `run.json` and
`preprocessing.joblib`. Graphormer-RT expects `fold_N/checkpoint_best.pt`.
The original training tables are unnecessary for this evaluation because
the archive contains the schema and the molecular-overlap labels.
