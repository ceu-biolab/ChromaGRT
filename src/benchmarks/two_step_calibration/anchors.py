"""Anchor selection by compound identifier.

Anchors are chosen from compound identifiers (molecule_id), never from row
positions, so every model evaluated on the same system gets the same anchors
regardless of how its result file is ordered. Stratified selection uses the
PREDICTED retention time only, so no label of an evaluated compound is used.
"""
from __future__ import annotations

import zlib

import numpy as np


def select_anchor_ids(ids, n_anchor, seed_key, strategy="random", scores=None):
    """Pick `n_anchor` identifiers of one system, independent of input order.

    random:     uniform without replacement from the sorted ids.
    stratified: split the ids, ranked by (score, id), into `n_anchor` equal-count
                bins and draw one id uniformly from each. `scores` must be the
                predicted RT aligned with `ids`.
    """
    ids = np.asarray(ids)
    if n_anchor > len(ids):
        raise ValueError(f"n_anchor={n_anchor} exceeds the {len(ids)} available ids")
    rng = np.random.default_rng(zlib.crc32(seed_key.encode()))
    if strategy == "random":
        return rng.choice(np.sort(ids), n_anchor, replace=False)
    if strategy == "stratified":
        if scores is None:
            raise ValueError("stratified selection requires scores")
        order = np.lexsort((ids, np.asarray(scores, float)))  # score, ties by id
        bins = np.array_split(ids[order], n_anchor)
        return np.array([rng.choice(bin_ids) for bin_ids in bins])
    raise ValueError(f"unknown strategy: {strategy!r}")
