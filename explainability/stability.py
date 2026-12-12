"""Explanation-stability metrics: how much do a cascade's explanations change between models?

Each model explains the SAME reference patients, giving signed probability-scale attributions
`phi[patient, head, feature]` and, for CVD, the share of attribution that is direct or flows through
the diabetes / hypertension mediators. Two models are compared with *distances* (0 = identical
explanation, larger = more different), so every metric reads the same way.

The point of the study is a contrast: models trained on different time windows (cross-window pairs)
versus models retrained on different samples of the SAME window (within-window pairs, the noise
floor). A cross-window distance only means drift if it is larger than that noise floor.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
from scipy.stats import rankdata

HEADS: tuple[str, ...] = ("diabetes", "hypertension", "cvd")
TOP_K = 3


@dataclass(frozen=True)
class ModelExplanations:
    """Explanations of one fitted cascade for a fixed list of reference patients."""

    window: str
    replicate: int
    phi: np.ndarray  # (n_patients, len(HEADS), n_features), signed, probability scale
    shares: np.ndarray  # (n_patients, 3): CVD direct, via diabetes, via hypertension (rows sum to 1)


def training_sample(n_rows: int, size: int, seed: int, replicate: int, disjoint: bool) -> np.ndarray:
    """Sorted row positions (within one window) that replicate `replicate` is trained on.

    disjoint=False: independent random subsamples; two replicates of the same window share about
    `size / n_rows` of their rows, so their explanations are more alike than two fresh samples would
    be (the within-window "noise floor" is biased low).
    disjoint=True: replicates are consecutive chunks of ONE fixed shuffle, so they share no rows and
    the floor is not biased by overlap (at the price of smaller models: size * replicates <= n_rows).
    """
    if size <= 0 or size > n_rows:
        raise ValueError(f"size must be in 1..{n_rows}, got {size}")
    if disjoint:
        if (replicate + 1) * size > n_rows:
            raise ValueError(f"replicate {replicate} needs rows {replicate * size}..{(replicate + 1) * size} of only {n_rows}")
        perm = np.random.default_rng(seed).permutation(n_rows)
        return np.sort(perm[replicate * size:(replicate + 1) * size])
    return np.sort(np.random.default_rng(seed + replicate).choice(n_rows, size=size, replace=False))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation of two 1-D vectors (ties get average ranks); NaN if either is constant."""
    ra, rb = rankdata(a), rankdata(b)
    if np.ptp(ra) == 0 or np.ptp(rb) == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def row_spearman(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Spearman correlation of each row of `a` with the same row of `b` (NaN for constant rows)."""
    ra, rb = rankdata(a, axis=1), rankdata(b, axis=1)
    ra, rb = ra - ra.mean(axis=1, keepdims=True), rb - rb.mean(axis=1, keepdims=True)
    denom = np.sqrt((ra**2).sum(axis=1) * (rb**2).sum(axis=1))
    out = np.full(len(a), np.nan)
    ok = denom > 0
    out[ok] = (ra[ok] * rb[ok]).sum(axis=1) / denom[ok]
    return out


def global_importance(phi_head: np.ndarray) -> np.ndarray:
    """Mean absolute attribution per feature over patients: (n_patients, n_features) -> (n_features,)."""
    return np.abs(phi_head).mean(axis=0)


def _top(values: np.ndarray, k: int) -> set[int]:
    return {int(i) for i in np.argsort(-values, kind="stable")[:k]}


def pair_distances(a: ModelExplanations, b: ModelExplanations, usable: Sequence[Sequence[int]]) -> dict[str, float]:
    """All distances between two models.

    `usable[h]` lists the feature indices head `h` can actually use. Features a head never reads
    have attribution exactly 0 in every model; leaving them in would make the models look more alike
    than they are, so each head is compared on its own usable features only.
    """
    out: dict[str, float] = {}
    for h, head in enumerate(HEADS):
        idx = list(usable[h])
        pa, pb = a.phi[:, h, idx], b.phi[:, h, idx]
        ga, gb = global_importance(pa), global_importance(pb)
        out[f"{head}_global_rank"] = 1.0 - spearman(ga, gb)
        out[f"{head}_top{TOP_K}"] = 1.0 - len(_top(ga, TOP_K) & _top(gb, TOP_K)) / TOP_K
        out[f"{head}_patient_rank"] = 1.0 - float(np.nanmean(row_spearman(pa, pb)))
        top1_a, top1_b = np.abs(pa).argmax(axis=1), np.abs(pb).argmax(axis=1)
        out[f"{head}_top1"] = 1.0 - float((top1_a == top1_b).mean())
    out["cvd_shares_tv"] = float(0.5 * np.abs(a.shares - b.shares).sum(axis=1).mean())
    return out


def distance_matrices(models: Sequence[ModelExplanations], usable: Sequence[Sequence[int]]) -> dict[str, np.ndarray]:
    """Symmetric (n_models x n_models) matrix per metric; the diagonal is 0."""
    n = len(models)
    mats: dict[str, np.ndarray] = {}
    for i, j in combinations(range(n), 2):
        for name, value in pair_distances(models[i], models[j], usable).items():
            mats.setdefault(name, np.zeros((n, n)))[i, j] = mats[name][j, i] = value
    return mats


def pair_indices(windows: Sequence[str]) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """(within-window pairs, cross-window pairs) of model indices."""
    within: list[tuple[int, int]] = []
    cross: list[tuple[int, int]] = []
    for i, j in combinations(range(len(windows)), 2):
        (within if windows[i] == windows[j] else cross).append((i, j))
    return within, cross


def _mean(dist: np.ndarray, pairs: Sequence[tuple[int, int]]) -> float:
    vals = np.array([dist[i, j] for i, j in pairs], dtype=float)
    return float(np.nanmean(vals)) if len(vals) and not np.isnan(vals).all() else float("nan")


def drift_statistic(dist: np.ndarray, windows: Sequence[str]) -> float:
    """Mean cross-window distance minus mean within-window distance (positive = drift beyond noise)."""
    within, cross = pair_indices(windows)
    return _mean(dist, cross) - _mean(dist, within)


def permutation_p_value(dist: np.ndarray, windows: Sequence[str], n_perm: int = 5000, seed: int = 42) -> float:
    """One-sided p for 'cross-window distance exceeds within-window distance'.

    Under the null (the time window does not matter) models are exchangeable, so the window labels
    are shuffled across models while keeping the group sizes. Returns (1 + #{T* >= T}) / (1 + n_perm).
    """
    observed = drift_statistic(dist, windows)
    if np.isnan(observed):
        return float("nan")
    rng = np.random.default_rng(seed)
    labels = np.array(windows)
    hits = 0
    for _ in range(n_perm):
        stat = drift_statistic(dist, list(rng.permutation(labels)))
        hits += stat >= observed - 1e-12
    return (1 + hits) / (1 + n_perm)


def summarize(dist: np.ndarray, windows: Sequence[str], order: Sequence[str], n_perm: int = 5000, seed: int = 42) -> dict[str, Any]:
    """Within vs cross summary for one metric, plus the mean for each window pair (time gap)."""
    within, cross = pair_indices(windows)
    by_pair: dict[str, float] = {}
    for a, b in combinations(order, 2):
        pairs = [(i, j) for i, j in combinations(range(len(windows)), 2) if {windows[i], windows[j]} == {a, b}]
        by_pair[f"{a}-{b}"] = _mean(dist, pairs)
    return {
        "within_mean": _mean(dist, within), "cross_mean": _mean(dist, cross),
        "drift_statistic": drift_statistic(dist, windows),
        "p_value": permutation_p_value(dist, windows, n_perm, seed),
        "n_within_pairs": len(within), "n_cross_pairs": len(cross),
        "by_window_pair": by_pair,
    }
