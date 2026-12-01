"""Compatibility with results from the original 14-variant CC matrix."""

LEGACY_VARIANTS = frozenset({
    "standard", "deterministic", "tanaka_mask", "condition_shift", "no_composition",
    "no_static", "no_gradient", "no_molecular_descriptors", "no_tanaka",
    "deterministic_no_tanaka", "column_onehot", "global_node_only", "film_only", "graphormer_shared",
})

# Exact source revisions for the expansion to 16 variants. The additional
# model branch is opt-in, so these edits preserve the original variants.
SOURCE_HASHES = {
    "experiments/cc_ablations/data.py": (
        "95bc70b17e1332268a9c5c61d2e44dc21705eaec134b58a84adc8672d9d67c6d",
        "0fbf8b2c99f01a6cccc9638a83acef85563bdd279fdeccdbddb3449288913231",
    ),
    "experiments/cc_ablations/matrix.py": (
        "84d929d9655e8a071699ebf087833ef4b30618116d60c0f8661c030ee40676af",
        "3c387aa6f037161bfd70431e2a78a2fa6d95a43159c3e84b60fc14e6f83bd550",
    ),
    "experiments/cc_ablations/run.py": (
        "4f310b369c65034066806cd5aa34e106ff0155b564d5b1f75708c65bc741fd82",
        "0e6d4bb619ad46ff848972a12493184f2706885f1065c2a21a2536fa535e7593",
    ),
    "src/training/model_backends/chromagrt_backend.py": (
        "68eeb8ed538f00d2e9ecfc3be5e53464f83348e3129376327e412f0a406197da",
        "3705f109585df00e3a97871b6c847bdf670cb75a1954e6284cd0a33640a7993d",
    ),
    "src/training/model_backends/chromagrt_dataset.py": (
        "d7c727a5a2c2d7104482a3ea69ba1d590e46b6ac2e4f01914ab7ff1af0476d41",
        "29cc969f06ce7dda0899654590ea236beb59ab0e922245eaee414497c9eca495",
    ),
    "src/training/model_backends/chromagrt_model.py": (
        "bcc6af8e84a077f1ad18bfca7ee244307b9099fd5c2546cec466fd31a8db2f52",
        "2e5de6a9592158cfbb850aa8ba63df9a3d45151171e8c1cf13d6f30fbceee2db",
    ),
}


def compatible_protocol(variant, protocol):
    implementation = protocol["implementation"]
    if variant in LEGACY_VARIANTS and all(
        implementation.get(path) == legacy for path, (legacy, _) in SOURCE_HASHES.items()
    ):
        return {
            **protocol,
            "implementation": {
                **implementation,
                **{path: current for path, (_, current) in SOURCE_HASHES.items()},
            },
        }
    return protocol
