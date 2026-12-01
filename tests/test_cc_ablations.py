import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from experiments.cc_ablations.aggregate import _paired, _pooled_metrics
from experiments.cc_ablations.compatibility import LEGACY_VARIANTS, SOURCE_HASHES
from experiments.cc_ablations.data import (
    UNKNOWN_COLUMN,
    _shared_graphormer_metadata,
    column_status,
    fit_preprocessor,
    read_manifest,
)
from experiments.cc_ablations.matrix import VARIANTS, model_config
from experiments.cc_ablations.run import _run_job, write_json
from experiments.condition_path_ablations.chromagrt_ablation_model import ABLATION_MODELS
from src.benchmarks.graphormer_rt.data.build_report_rp_inputs import ADDITIVES, SOLVENTS
from src.training.model_backends.chromagrt_dataset import (
    MOLECULAR_DESCRIPTOR_COLUMNS,
    STATIC_CONDITION_COLUMNS,
    TANAKA_COLUMNS,
    TANAKA_MISSING_COLUMNS,
    resolve_tanaka_indices,
)
from src.training.model_backends.chromagrt_model import ChromaGRTRegressor


class CCAblationTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.descriptors = Path(work.name) / "molecular.tsv"
        pd.DataFrame({
            "inchi": ["a", "b", "c"],
            "mono_iso_mass": [100.0, 200.0, 150.0],
            "xlogp": [0.5, 1.0, 0.7],
        }).to_csv(self.descriptors, sep="\t", index=False)
        self.identities = pd.Series({"cc1": "column a", "cc2": "column b", "cc3": "column c"})
        input_columns = {
            "column.usp.code_L1": [1.0, 0.0, 0.0],
            "column.usp.code_L109": [0.0, 0.0, 0.0],
            "column.usp.code_L7": [0.0, 1.0, 0.0],
            "column.usp.code_nan": [0.0, 0.0, 1.0],
            **{field: [1.0, 0.0, 0.0] for field in TANAKA_MISSING_COLUMNS},
            **{field: [10.0, 20.0, 30.0] for field in STATIC_CONDITION_COLUMNS[:6]},
            **{field: [0.0, 1.0, 4.0] for field in TANAKA_COLUMNS},
            **{
                f"eluent.{phase}.{field}": [2.0, 3.0, 4.0]
                for phase in ("A", "B") for field in (*SOLVENTS, *ADDITIVES, "pH")
            },
            **{
                f"{field}_{i}": [float(i + 1)] * 3
                for i in range(5) for field in ("t [min]", "B [%]", "flow rate [ml/min]")
            },
        }
        self.frame = pd.DataFrame({
            "cc_id": ["cc1", "cc2", "cc3"],
            "molecule_id": ["mol1", "mol2", "mol3"],
            "formula": ["x", "x", "x"],
            "inchi.std": ["a", "b", "c"],
            "rt": [1.0, 2.0, 3.0],
            **input_columns,
        })
        self.raw = self.frame.set_index("cc_id").assign(column_identity=self.identities)
        for i in range(5):
            self.raw[f"A [%]_{i}"] = 100.0 - self.raw[f"B [%]_{i}"]

    def fit(self, name):
        config = model_config(name, 42, "cpu", 1, 0)
        train, processor = fit_preprocessor(
            self.frame.iloc[:2], config, VARIANTS[name].metadata, self.raw, self.descriptors,
        )
        return config, train, processor

    def test_unknown_column_is_a_distinct_training_fold_feature(self):
        _, train, processor = self.fit("column_onehot")
        self.assertEqual(processor.vocabulary, ("column a", "column b"))
        self.assertEqual(train[UNKNOWN_COLUMN].tolist(), [0, 0])
        test = self.frame.iloc[[2]].reset_index(drop=True)
        transformed = processor.transform(test, self.raw)
        self.assertEqual(transformed[list(processor.condition_columns[-3:])].iloc[0].tolist(), [0, 0, 1])
        self.assertEqual(column_status(test, self.identities, processor.vocabulary).tolist(), ["unseen"])
        self.assertFalse(set(processor.condition_columns) & set((*TANAKA_COLUMNS, *TANAKA_MISSING_COLUMNS)))

    def test_usp_categories_absent_from_training_are_mapped_to_unknown(self):
        raw = self.frame.iloc[[2]].reset_index(drop=True)
        # Use the existing fold schema with an unseen USP type in the test row.
        _, processor = fit_preprocessor(
            self.frame.iloc[:2], model_config("standard", 42, "cpu", 1, 0), "full", self.raw, self.descriptors,
        )
        raw["column.usp.code_nan"] = 0.0
        raw["column.usp.code_L109"] = 1.0
        transformed = processor.transform(raw, self.raw)
        self.assertEqual(transformed["column.usp.code_L109"].item(), 0.0)
        self.assertEqual(transformed["column.usp.code_nan"].item(), 1.0)

    def test_metadata_ablation_retains_identical_values_for_retained_features(self):
        _, standard, reference = self.fit("standard")
        _, deterministic, deterministic_processor = self.fit("deterministic")
        removed = {
            "no_tanaka": set((*TANAKA_COLUMNS, *TANAKA_MISSING_COLUMNS)),
            "no_molecular_descriptors": set(MOLECULAR_DESCRIPTOR_COLUMNS),
            "no_static": set(STATIC_CONDITION_COLUMNS),
            "no_gradient": {col for col in reference.condition_columns if col.startswith(("t [", "B [", "flow rate ["))},
            "no_composition": {
                col for col in reference.condition_columns
                if col.startswith(("column.usp", "eluent.")) and not col.endswith(".pH")
            },
            "film_only": set(),
            "global_node_only": set(),
            "tanaka_mask": set(),
        }
        for name, expected in removed.items():
            with self.subTest(name=name):
                _, train, processor = self.fit(name)
                kept = processor.condition_columns
                self.assertEqual(set(reference.condition_columns) - set(kept), expected)
                pd.testing.assert_frame_equal(train[kept], standard[kept])
        _, shift, processor = self.fit("condition_shift")
        pd.testing.assert_frame_equal(shift[processor.condition_columns], deterministic[deterministic_processor.condition_columns])

    def test_standard_mask_uses_the_scaled_unavailable_tanaka_token_only_while_training(self):
        config, _, processor = self.fit("tanaka_mask")
        values, flags = resolve_tanaka_indices(processor.condition_columns)
        config.update(tanaka_block_dropout=1.0, tanaka_value_indices=values, tanaka_missing_indices=flags)
        model = ChromaGRTRegressor(len(processor.condition_columns), 0, 1, config)
        data = torch.full((3, len(processor.condition_columns)), 9.0)
        masked = model._apply_tanaka_block_dropout(data)
        expected = torch.tensor([-1.0] * len(TANAKA_COLUMNS)).expand(3, -1)
        torch.testing.assert_close(masked[:, values], expected)
        torch.testing.assert_close(masked[:, flags], torch.ones_like(expected))
        keep = [i for i in range(data.shape[1]) if i not in (*values, *flags)]
        torch.testing.assert_close(masked[:, keep], data[:, keep])
        model.eval()
        torch.testing.assert_close(model._apply_tanaka_block_dropout(data), data)

    def test_graphormer_projection_has_only_the_shared_information(self):
        frame = self.frame.copy()
        frame.loc[0, "eluent.A.acn"] = 80.0
        raw = self.raw.copy()
        raw.loc["cc1", ["B [%]_0", "B [%]_1", "B [%]_2", "B [%]_3", "B [%]_4"]] = [1.0, 1.0, 1.0, 1.0, 95.0]
        projected = _shared_graphormer_metadata(frame, raw)
        self.assertEqual(projected.loc[0, "eluent.A.acn"], 1.0)
        self.assertEqual(projected.loc[0, "eluent.A.h2o"], 0.0)
        self.assertEqual(projected.loc[0, "eluent.A.formic"], 1.0)
        self.assertEqual(projected.loc[0, "B [%]_0"], 1.0)
        self.assertEqual(projected.loc[0, "t [min]_1"], 240.0)
        self.assertEqual(projected.loc[0, "B [%]_2"], 95.0)
        _, _, processor = self.fit("graphormer_shared")
        columns = set(processor.condition_columns)
        self.assertTrue(set((*TANAKA_COLUMNS, *MOLECULAR_DESCRIPTOR_COLUMNS)).issubset(columns))
        self.assertFalse(columns & {"column.usp.code_L7", "t [min]_0", "B [%]_4", "flow rate [ml/min]_0", *TANAKA_MISSING_COLUMNS})

    def test_shift_without_film_keeps_the_inputs_and_mask(self):
        baseline, baseline_train, reference = self.fit("condition_shift")
        config, train, processor = self.fit("condition_shift_no_film")
        self.assertEqual(config, baseline)
        self.assertEqual(processor.condition_columns, reference.condition_columns)
        pd.testing.assert_frame_equal(train[processor.condition_columns], baseline_train[reference.condition_columns])
        values, flags = resolve_tanaka_indices(processor.condition_columns)
        config.update(tanaka_value_indices=values, tanaka_missing_indices=flags)
        dimension = len(processor.condition_columns)
        original = ChromaGRTRegressor(dimension, 0, 1, config)
        ablation = ABLATION_MODELS[VARIANTS["condition_shift_no_film"].condition_path](dimension, 0, 1, config)
        self.assertEqual(set(original.state_dict()) - set(ablation.state_dict()), {"film.weight", "film.bias"})
        self.assertEqual(sum(p.numel() for p in original.film.parameters()), 131584)
        inputs = torch.ones((16, dimension))
        torch.manual_seed(42)
        expected = original._apply_tanaka_block_dropout(inputs)
        torch.manual_seed(42)
        torch.testing.assert_close(ablation._apply_tanaka_block_dropout(inputs), expected)

    def test_shift_shared_masks_the_values_without_missingness_indicators(self):
        config, _, processor = self.fit("condition_shift_graphormer_shared")
        columns = processor.condition_columns
        self.assertFalse(set(columns) & set(TANAKA_MISSING_COLUMNS))
        with self.assertRaisesRegex(ValueError, "Missing columns"):
            resolve_tanaka_indices(columns)
        values, flags = resolve_tanaka_indices(columns, mask_without_missingness=True)
        self.assertEqual(flags, ())
        self.assertTrue(config["tanaka_mask_without_missingness"])
        self.assertEqual(config["tanaka_block_dropout"], 0.5)
        data = torch.ones((64, len(columns)))
        config.update(tanaka_value_indices=values, tanaka_missing_indices=flags)
        for probability in (0, 0.5, 1):
            with self.subTest(probability=probability):
                model = ChromaGRTRegressor(len(columns), 0, 1, {**config, "tanaka_block_dropout": probability})
                torch.manual_seed(42)
                masked = model._apply_tanaka_block_dropout(data)
                torch.manual_seed(42)
                dropped = torch.rand(len(data)) < probability
                expected = data.clone()
                expected[:, values] = (~dropped).float().unsqueeze(1)
                torch.testing.assert_close(masked, expected)
                model.eval()
                torch.testing.assert_close(model._apply_tanaka_block_dropout(data), data)

    def test_resume_accepts_audited_legacy_hashes_and_rejects_changed_inputs(self):
        directory = self.descriptors.parent
        old_hashes = {path: old for path, (old, _) in SOURCE_HASHES.items()}
        new_hashes = {path: new for path, (_, new) in SOURCE_HASHES.items()}
        self.assertEqual(len(LEGACY_VARIANTS), 14)
        self.assertTrue(LEGACY_VARIANTS.issubset(VARIANTS))
        spec = {
            "fold": 0, "condition_path": "both", "variant": "standard",
            "model": {"max_epochs": 250},
            "protocol": {"implementation": new_hashes, "sha256": {"descriptors": "same"}},
        }
        legacy = {**spec, "protocol": {**spec["protocol"], "implementation": old_hashes}}
        write_json(directory / "fit.json", {})
        args = SimpleNamespace(phase="fit")
        write_json(directory / "run.json", legacy)
        _run_job(directory, spec, args, self.raw, None, None)

        for field, value in (
            ("sha256", {"descriptors": "different"}),
            ("implementation", {**old_hashes, "experiments/cc_ablations/data.py": "unknown"}),
        ):
            changed = {**legacy, "protocol": {**legacy["protocol"], field: value}}
            write_json(directory / "run.json", changed)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Run inputs or settings changed"):
                _run_job(directory, spec, args, self.raw, None, None)
        write_json(directory / "run.json", {**legacy, "model": {"max_epochs": 1}})
        with self.assertRaisesRegex(ValueError, "Run inputs or settings changed"):
            _run_job(directory, spec, args, self.raw, None, None)

    def test_manifest_rejects_split_conditions(self):
        path = self.descriptors.with_name("manifest.tsv")
        self.frame.assign(base_fold=[0, 1, 2]).to_csv(path, sep="\t", index=False)
        self.assertEqual(read_manifest(path).base_fold.tolist(), [0, 1, 2])
        self.frame.assign(cc_id=["same", "same", "other"], base_fold=[0, 1, 2]).to_csv(path, sep="\t", index=False)
        with self.assertRaisesRegex(ValueError, "multiple base folds"):
            read_manifest(path)

    def test_metrics_pool_observations_and_reject_unpaired_cohorts(self):
        predictions = self.frame.assign(
            pred_rt=[2.0, 4.0, 12.0],
            fold=[0, 0, 1],
            column_status=["seen", "seen", "unseen"],
            duration_seconds=[100.0, 100.0, 90.0],
        )
        metrics = _pooled_metrics(predictions)
        self.assertAlmostEqual(metrics["mae_s"], 4.0)
        self.assertAlmostEqual(metrics["rmse_s"], np.sqrt(86 / 3))
        self.assertAlmostEqual(metrics["mae_pct_duration"], 13 / 3)
        pairs = _paired(predictions, predictions.assign(pred_rt=predictions.rt + 1), ["fold"])
        self.assertAlmostEqual(pairs.delta_mae_s.mean(), 3.0)
        with self.assertRaisesRegex(ValueError, "identical observations"):
            _paired(predictions.iloc[:-1], predictions, ["fold"])


if __name__ == "__main__":
    unittest.main()
