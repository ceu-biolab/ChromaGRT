"""Fixed CC model configurations and pre-specified contrasts."""

from dataclasses import dataclass, field

from src.training.model_backends.chromagrt_defaults import DEFAULT_CHROMAGRT_CONFIG


DEFAULT_SEEDS = (42, 43, 44)


@dataclass(frozen=True)
class Variant:
    model: dict = field(default_factory=dict)
    condition_path: str = "both"
    metadata: str = "full"


DETERMINISTIC = {"condition_normalization": "deterministic"}
MASK_TANAKA = {"tanaka_block_dropout": 0.5}
CONDITION_SHIFT = {**DETERMINISTIC, **MASK_TANAKA}
NO_TANAKA = {"use_tanaka": False}
VARIANTS = {
    "standard": Variant(),
    "deterministic": Variant(DETERMINISTIC),
    "tanaka_mask": Variant(MASK_TANAKA),
    "condition_shift": Variant(CONDITION_SHIFT),
    "no_composition": Variant({"excluded_condition_blocks": ("composition",)}),
    "no_static": Variant({"excluded_condition_blocks": ("static",)}),
    "no_gradient": Variant({"excluded_condition_blocks": ("gradient",)}),
    "no_molecular_descriptors": Variant({"excluded_molecular_descriptors": ("mono_iso_mass", "xlogp")}),
    "no_tanaka": Variant(NO_TANAKA),
    "deterministic_no_tanaka": Variant({**DETERMINISTIC, **NO_TANAKA}),
    "column_onehot": Variant(NO_TANAKA, metadata="column_onehot"),
    "global_node_only": Variant(condition_path="global_node_only"),
    "film_only": Variant(condition_path="film_only"),
    "graphormer_shared": Variant(metadata="graphormer_shared"),
    "condition_shift_no_film": Variant(CONDITION_SHIFT, condition_path="global_node_only"),
    "condition_shift_graphormer_shared": Variant(CONDITION_SHIFT, metadata="graphormer_shared"),
}

# Deltas are always candidate minus reference on the same observations and seed.
CONTRASTS = {
    "deterministic_from_standard": ("deterministic", "standard"),
    "mask_from_standard": ("tanaka_mask", "standard"),
    "shift_from_standard": ("condition_shift", "standard"),
    "mask_given_deterministic": ("condition_shift", "deterministic"),
    "deterministic_given_mask": ("condition_shift", "tanaka_mask"),
    "remove_composition": ("no_composition", "standard"),
    "remove_static": ("no_static", "standard"),
    "remove_gradient": ("no_gradient", "standard"),
    "remove_molecular_descriptors": ("no_molecular_descriptors", "standard"),
    "remove_tanaka": ("no_tanaka", "standard"),
    "remove_tanaka_given_deterministic": ("deterministic_no_tanaka", "deterministic"),
    "omit_vs_mask_tanaka": ("deterministic_no_tanaka", "condition_shift"),
    "replace_tanaka_with_column": ("column_onehot", "standard"),
    "add_column_identity_without_tanaka": ("column_onehot", "no_tanaka"),
    "remove_film": ("global_node_only", "standard"),
    "remove_global_node": ("film_only", "standard"),
    "restrict_to_shared_metadata": ("graphormer_shared", "standard"),
    "remove_film_given_condition_shift": ("condition_shift_no_film", "condition_shift"),
    "restrict_to_shared_metadata_given_condition_shift": ("condition_shift_graphormer_shared", "condition_shift"),
}


def model_config(name, seed, accelerator, max_epochs, num_workers):
    return {
        **DEFAULT_CHROMAGRT_CONFIG,
        **VARIANTS[name].model,
        "seed": seed,
        "accelerator": accelerator,
        "max_epochs": max_epochs,
        "num_workers": num_workers,
    }
