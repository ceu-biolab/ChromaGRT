"""Audit the CC assignments and fit transformations within each training fold."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmarks.graphormer_rt.data.build_report_rp_inputs import ADDITIVES, SOLVENTS, USPS
from src.benchmarks.shared_folds.asset_generation import (
    _graphormer_rt_gradient_block,
    _organic_phase_from_gradient,
)
from src.training.functions.splitted_sets_functions import (
    FOLD_IMPUTATION_COLUMNS,
    _fit_fold_metadata_imputer,
    _gradient_flow_columns,
    add_moldescs,
    get_deterministic_input_data,
    get_scaled_datasets,
    get_scaled_input_train_data,
    get_scaled_moldesc_testval,
    get_scaled_moldescs_train,
)
from src.training.model_backends.chromagrt_dataset import (
    MOLECULAR_DESCRIPTOR_COLUMNS,
    STATIC_CONDITION_COLUMNS,
    TANAKA_COLUMNS,
    get_condition_columns,
)


KEYS = ["cc_id", "molecule_id", "inchi.std"]
SPLIT_FILES = {"train": "train_data.tsv", "valid": "val_data.tsv", "test": "test_data.tsv"}
UNKNOWN_COLUMN = "column_onehot_unknown"
USP_PREFIX = "column.usp.code_"
USP_UNKNOWN = "column.usp.code_nan"


def digest_file(path):
    with path.open("rb") as source:
        digest = sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def read_manifest(path):
    manifest = pd.read_csv(path, sep="\t", dtype=dict.fromkeys(KEYS, str))
    if manifest[[*KEYS, "base_fold"]].isna().any().any() or manifest.duplicated(KEYS).any():
        raise ValueError(f"Missing assignments or non-unique observation keys in {path}")
    if manifest.groupby("cc_id").base_fold.nunique().ne(1).any():
        raise ValueError(f"Conditions spanning multiple base folds in {path}")
    folds = sorted(manifest.base_fold.unique())
    if len(folds) < 3 or folds != list(range(len(folds))):
        raise ValueError("Expected at least three contiguous base folds starting at zero")
    manifest["base_fold"] = manifest.base_fold.astype(int)
    return manifest


def read_raw_conditions(condition_map, raw_columns, raw_gradients, condition_ids):
    """Resolve the original identical-condition groups and audit their membership."""
    mapping = pd.read_csv(condition_map, sep="\t", dtype=str)
    mapping = mapping.loc[mapping.cc_id.isin(condition_ids), ["cc_id", "dir_id"]]
    if set(mapping.cc_id) != set(condition_ids) or mapping.dir_id.isna().any():
        raise ValueError("The RepoRT directory mapping must cover every manifest condition")
    columns = pd.read_csv(raw_columns, sep="\t", dtype={"dir_id": str})
    gradients = pd.read_csv(raw_gradients, sep="\t", dtype={"dir_id": str})
    conditions = mapping.merge(columns, validate="one_to_one").merge(
        gradients, on="dir_id", validate="one_to_one"
    )
    if len(conditions) != len(mapping):
        raise ValueError("Missing raw metadata for mapped RepoRT directories")

    # Use the same missing-value conventions as the original RepoRT grouping.
    signature = conditions[list(columns.columns.drop("dir_id"))].fillna(-1)
    gradient_fields = list(gradients.columns.drop("dir_id"))
    signature = pd.concat([signature, conditions[gradient_fields].fillna(0)], axis=1)
    unique_groups = pd.concat([signature, conditions.cc_id], axis=1).drop_duplicates()
    if unique_groups.duplicated("cc_id").any() or unique_groups.drop(columns="cc_id").duplicated().any():
        raise ValueError("Raw condition signatures do not match the published cc_id groups")

    by_condition = conditions.drop_duplicates("cc_id").set_index("cc_id").copy()
    # Chemistry/product name. Dimensions and acquisition settings stay outside the ID.
    names = (
        by_condition["column.name"].astype("string").str.normalize("NFKC")
        .str.casefold().str.replace(r"\s+", " ", regex=True).str.strip()
    )
    by_condition["column_identity"] = names.mask(names.fillna("").isin(
        {"", "-", "unknown", "not available", "n/a", "na", "none", "nan"}
    ))
    return by_condition


def read_split(asset_dir, fold, split, **options):
    return pd.read_csv(
        split_path(asset_dir, fold, split),
        sep="\t",
        dtype=dict.fromkeys(KEYS, str),
        **options,
    )


def split_path(asset_dir, fold, split):
    return asset_dir / "chromagrt_splits" / f"fold_{fold}" / SPLIT_FILES[split]


def validate_split(frame, manifest, fold, split, raw):
    inner = (fold + 1) % manifest.base_fold.nunique()
    expected = {
        "train": ~manifest.base_fold.isin((fold, inner)),
        "valid": manifest.base_fold.eq(inner),
        "test": manifest.base_fold.eq(fold),
    }[split]
    if set(frame.split) != {split}:
        raise ValueError(f"Unexpected split labels in fold {fold} {split}")
    actual_keys = pd.MultiIndex.from_frame(frame[KEYS])
    expected_keys = pd.MultiIndex.from_frame(manifest.loc[expected, KEYS])
    if not actual_keys.is_unique or len(actual_keys) != len(expected_keys) or not actual_keys.isin(expected_keys).all():
        raise ValueError(f"Rows in fold {fold} {split} do not match the CC manifest")
    raw_missing = raw[list(FOLD_IMPUTATION_COLUMNS)].isna()
    for column in FOLD_IMPUTATION_COLUMNS:
        if (frame.cc_id.map(raw_missing[column]) & frame[column].notna()).any():
            raise ValueError(
                f"Fold {fold} {split} has filled raw {column} values. "
                "Use the pre-imputation RepoRT reconstruction."
            )
    for time, flow in _gradient_flow_columns(frame):
        needs_imputation = raw[time].notna() & raw[flow].isna() & raw["column.flowrate"].isna()
        already_filled = frame[flow].notna() & frame[flow].ge(0)
        if (frame.cc_id.map(needs_imputation) & already_filled).any():
            raise ValueError(f"Fold {fold} {split} has pre-imputed {flow} values")


def validate_fold(asset_dir, manifest, fold, raw, splits=SPLIT_FILES):
    report = {}
    for split in splits:
        frame = read_split(
            asset_dir, fold, split,
            usecols=lambda name: (
                name in [*KEYS, "split", *FOLD_IMPUTATION_COLUMNS]
                or name.startswith(("t [min]_", "flow rate [ml/min]_"))
            ),
        )
        validate_split(frame, manifest, fold, split, raw)
        report[split] = {
            "observations": len(frame),
            "conditions": frame.cc_id.nunique(),
            "sha256": digest_file(split_path(asset_dir, fold, split)),
        }
    return report


def column_status(frame, identities, vocabulary):
    names = frame.cc_id.map(identities)
    return pd.Series(
        np.select([names.isna(), names.isin(vocabulary)], ["unrecorded", "seen"], default="unseen"),
        index=frame.index,
    )


def add_column_onehot(frame, identities, vocabulary):
    names = frame.cc_id.map(identities)
    columns = {f"column_onehot_{i}": names.eq(name).fillna(False) for i, name in enumerate(vocabulary)}
    columns[UNKNOWN_COLUMN] = ~names.isin(vocabulary)
    return pd.concat([frame, pd.DataFrame(columns, index=frame.index, dtype=float)], axis=1)


def _shared_graphormer_metadata(frame, raw_conditions):
    """Keep only quantities shared with the Graphormer-RT column encoder."""
    result = frame.copy()
    other_usp = [column for column in frame if column.startswith(USP_PREFIX) and column[len(USP_PREFIX):] not in USPS]
    result[USP_UNKNOWN] = frame[other_usp].max(axis=1)
    raw_gradients = raw_conditions.loc[frame.cc_id.unique()]
    swap = frame.cc_id.map(raw_gradients.apply(_organic_phase_from_gradient, axis=1)).eq("A")
    for field in (*SOLVENTS, *ADDITIVES, "pH"):
        a, b = (f"eluent.{phase}.{field}" for phase in ("A", "B"))
        result[a] = frame[a].where(~swap, frame[b])
        result[b] = frame[b].where(~swap, frame[a])
    for phase in ("A", "B"):
        solvents = [f"eluent.{phase}.{solvent}" for solvent in SOLVENTS]
        dominant = result[solvents].idxmax(axis=1)
        present = result[solvents].max(axis=1).gt(0)
        for column in solvents:
            result[column] = (dominant.eq(column) & present).astype(float)
        for additive in ADDITIVES:
            column = f"eluent.{phase}.{additive}"
            result[column] = np.ceil(result[column]).ne(0).astype(float)

    # Reuse the corrected asset builder. Raw times are in minutes, and the
    # ChromaGRT condition scaler expects seconds.
    points = raw_gradients.apply(_graphormer_rt_gradient_block, axis=1, result_type="expand").astype(float)
    for i in range(4):
        result[f"t [min]_{i}"] = frame.cc_id.map(points[2 * i]) * 60
        result[f"B [%]_{i}"] = frame.cc_id.map(points[2 * i + 1])
    return result


def _map_unseen_usp(frame, observed):
    unseen = [column for column in frame if column.startswith(USP_PREFIX) and column not in observed and column != USP_UNKNOWN]
    if not unseen:
        return frame
    frame = frame.copy()
    frame[USP_UNKNOWN] = frame[[USP_UNKNOWN, *unseen]].max(axis=1)
    frame[unseen] = 0.0
    return frame


def _join_descriptors(frame, descriptor_path):
    joined = add_moldescs(frame, descriptor_path)
    if not joined[KEYS].equals(frame[KEYS].reset_index(drop=True)):
        raise ValueError(f"Molecular descriptors in {descriptor_path} changed the observation cohort or order")
    return joined


@dataclass
class FoldPreprocessor:
    normalization: str
    metadata: str
    descriptor_path: Path
    vocabulary: tuple
    usp_observed: tuple
    condition_columns: list
    molecular_scaler: object
    condition_scaler: object
    metadata_means: dict | None

    def transform(self, frame, raw_conditions):
        frame = _join_descriptors(frame, self.descriptor_path)
        frame = get_scaled_moldesc_testval(frame, self.molecular_scaler)
        if self.metadata == "graphormer_shared":
            frame = _shared_graphormer_metadata(frame, raw_conditions)
        frame = _map_unseen_usp(frame, self.usp_observed)
        if self.normalization == "standard":
            frame = get_scaled_datasets(frame, self.condition_scaler)
        else:
            frame = get_deterministic_input_data(frame, fold_metadata_means=self.metadata_means)
        if self.metadata == "column_onehot":
            frame = add_column_onehot(frame, raw_conditions["column_identity"], self.vocabulary)
        self.check_inputs(frame)
        return frame

    def check_inputs(self, frame):
        if not np.isfinite(frame[self.condition_columns].to_numpy(dtype=np.float32)).all():
            raise ValueError("Nonfinite model inputs after fold preprocessing")


def fit_preprocessor(train, config, metadata, raw_conditions, descriptor_path):
    identities = raw_conditions["column_identity"]
    vocabulary = tuple(sorted(train.cc_id.map(identities).dropna().unique()))
    train = _join_descriptors(train, descriptor_path)
    train, molecular_scaler = get_scaled_moldescs_train(train)
    if metadata == "graphormer_shared":
        train = _shared_graphormer_metadata(train, raw_conditions)
    usp_observed = tuple(column for column in train if column.startswith(USP_PREFIX) and train[column].gt(0).any())

    condition_scaler = metadata_means = None
    normalization = config["condition_normalization"]
    if normalization == "standard":
        train, condition_scaler = get_scaled_input_train_data(train)
    else:
        metadata_means = _fit_fold_metadata_imputer(train)
        train = get_deterministic_input_data(train, fold_metadata_means=metadata_means)

    columns = get_condition_columns(
        train,
        using_moldescs=True,
        include_tanaka=config["use_tanaka"],
        excluded_blocks=config["excluded_condition_blocks"],
        excluded_molecular_descriptors=config["excluded_molecular_descriptors"],
    )
    if metadata == "column_onehot":
        train = add_column_onehot(train, identities, vocabulary)
        columns += [name for name in train if name.startswith("column_onehot_")]
    if metadata == "graphormer_shared":
        shared = {
            *STATIC_CONDITION_COLUMNS, *TANAKA_COLUMNS, *MOLECULAR_DESCRIPTOR_COLUMNS,
            *(f"eluent.{phase}.{field}" for phase in ("A", "B") for field in (*SOLVENTS, *ADDITIVES)),
            *(f"t [min]_{i}" for i in range(1, 4)),
            *(f"B [%]_{i}" for i in range(4)),
        }
        shared_usp = {f"{USP_PREFIX}{code}" for code in (*USPS, "nan")}
        columns = [column for column in columns if column in shared_usp or column in shared]

    if config["tanaka_block_dropout"]:
        if metadata == "graphormer_shared":
            config["tanaka_mask_without_missingness"] = True
        if condition_scaler is not None:
            # Transform the same raw unavailable token (value 0, indicator 1).
            positions = [list(condition_scaler.feature_names_in_).index(column) for column in TANAKA_COLUMNS]
            config["tanaka_mask_values"] = (-condition_scaler.mean_[positions] / condition_scaler.scale_[positions]).tolist()

    preprocessor = FoldPreprocessor(
        normalization, metadata, descriptor_path, vocabulary, usp_observed, columns,
        molecular_scaler, condition_scaler, metadata_means,
    )
    preprocessor.check_inputs(train)
    return train, preprocessor
