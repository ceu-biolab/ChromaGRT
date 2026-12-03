"""Anchor selection by compound identifier.

Anchors are chosen from compound identifiers (molecule_id), never from row
positions, so every model evaluated on the same system gets the same anchors
regardless of how its result file is ordered.

Strategies:
  random      uniform without replacement. Mimics anchors that happen to be
              identified (e.g. spectral-library hits).
  stratified  spread over the run by OBSERVED retention time. Mimics a designed
              set of calibrants chosen to span the gradient (e.g. a homologous
              standard series). It depends only on observed RTs, which are the
              same for every model, so the anchors are shared across models.
              The bins are placed using the observed RTs of all compounds of the
              system; this guarantees anchors near both ends of the run, as a
              designed calibrant set would, and is therefore more favourable
              than random selection.
"""
from __future__ import annotations

import zlib

import numpy as np


def _stratified_by_observed_rt(ids, observed_rt, n_anchor, rng):
    """One anchor per equal-width bin of observed RT; empty bins take the nearest free id.

    The observed-RT range [min, max] is split into `n_anchor` bins of equal width
    (designed calibrants are spaced evenly in time). Each non-empty bin contributes
    one id drawn uniformly from its members. Each empty bin then takes the not yet
    selected id whose observed RT is closest to the bin centre (ties broken by id),
    so exactly `n_anchor` distinct ids are returned.
    """
    lo, hi = float(observed_rt.min()), float(observed_rt.max())
    if hi == lo:  # degenerate system: no spread to stratify on
        return rng.choice(ids, n_anchor, replace=False)
    edges = np.linspace(lo, hi, n_anchor + 1)
    bin_of = np.clip(np.searchsorted(edges, observed_rt, side="right") - 1, 0, n_anchor - 1)
    chosen, empty_bins = [], []
    for b in range(n_anchor):
        members = ids[bin_of == b]
        if len(members):
            chosen.append(rng.choice(members))
        else:
            empty_bins.append(b)
    for b in empty_bins:
        centre = 0.5 * (edges[b] + edges[b + 1])
        free = ~np.isin(ids, chosen)
        order = np.lexsort((ids[free], np.abs(observed_rt[free] - centre)))  # distance, then id
        chosen.append(ids[free][order[0]])
    return np.array(chosen)


def select_anchor_ids(ids, n_anchor, seed_key, strategy="random", observed_rt=None):
    """Pick `n_anchor` identifiers of one system, independent of input order.

    ids:         compound identifiers (molecule_id) of one system.
    seed_key:    string hashed into the RNG seed, e.g. "cc|0|0390|3".
    strategy:    "random" or "stratified" (see module docstring).
    observed_rt: observed RT aligned with `ids`; required for "stratified".
    """
    ids = np.asarray(ids)
    if n_anchor > len(ids):
        raise ValueError(f"n_anchor={n_anchor} exceeds the {len(ids)} available ids")
    rng = np.random.default_rng(zlib.crc32(seed_key.encode()))
    order = np.argsort(ids, kind="stable")  # canonical order: result independent of input order
    ids = ids[order]
    if strategy == "random":
        return rng.choice(ids, n_anchor, replace=False)
    if strategy == "stratified":
        if observed_rt is None:
            raise ValueError("stratified selection requires observed_rt")
        observed_rt = np.asarray(observed_rt, float)[order]
        return _stratified_by_observed_rt(ids, observed_rt, n_anchor, rng)
    raise ValueError(f"unknown strategy: {strategy!r}")
