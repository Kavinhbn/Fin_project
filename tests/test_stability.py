import numpy as np
import pytest
from scipy.stats import spearmanr

from explainability.stability import (
    HEADS,
    ModelExplanations,
    distance_matrices,
    drift_statistic,
    global_importance,
    pair_distances,
    pair_indices,
    permutation_p_value,
    row_spearman,
    spearman,
    summarize,
    training_sample,
)

N_PATIENTS, N_FEATURES = 40, 6
ALL = [list(range(N_FEATURES))] * len(HEADS)


def make_model(window: str, replicate: int, importance: np.ndarray, noise: float, seed: int) -> ModelExplanations:
    """phi = per-feature importance x random signed effect (+ model-specific noise)."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(N_PATIENTS, len(HEADS), N_FEATURES)) * importance[None, :, :]
    phi = base + rng.normal(scale=noise, size=base.shape)
    shares = rng.dirichlet([5, 2, 2], size=N_PATIENTS)
    return ModelExplanations(window, replicate, phi, shares)


@pytest.fixture()
def importance() -> np.ndarray:
    # strictly decreasing per head so rankings are unambiguous
    return np.tile(np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0]), (len(HEADS), 1))


def test_spearman_known_values():
    assert spearman(np.array([1, 2, 3, 4]), np.array([10, 20, 30, 40])) == pytest.approx(1.0)
    assert spearman(np.array([1, 2, 3, 4]), np.array([4, 3, 2, 1])) == pytest.approx(-1.0)
    assert np.isnan(spearman(np.array([1, 1, 1]), np.array([1, 2, 3])))
    a, b = np.array([1, 2, 2, 5, 7]), np.array([3, 1, 4, 4, 9])
    assert spearman(a, b) == pytest.approx(spearmanr(a, b)[0])  # ties handled like scipy


def test_row_spearman_matches_scipy_per_row_and_nans_constant_rows():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(5, 7)), rng.normal(size=(5, 7))
    a[2] = 1.0  # constant row
    got = row_spearman(a, b)
    assert np.isnan(got[2])
    for i in (0, 1, 3, 4):
        assert got[i] == pytest.approx(spearmanr(a[i], b[i])[0])


def test_identical_models_have_zero_distance(importance):
    m = make_model("A", 0, importance, 0.0, 1)
    d = pair_distances(m, m, ALL)
    assert set(d) >= {"diabetes_global_rank", "cvd_top1", "cvd_shares_tv", "hypertension_patient_rank", "cvd_top3"}
    assert all(v == pytest.approx(0.0, abs=1e-12) for v in d.values())


def test_reversed_importance_is_maximally_different(importance):
    a = make_model("A", 0, importance, 0.0, 1)
    b = ModelExplanations("B", 0, a.phi[:, :, ::-1].copy(), a.shares)  # feature order reversed
    d = pair_distances(a, b, ALL)
    for head in HEADS:
        assert d[f"{head}_global_rank"] > 1.8  # 1 - rho with rho close to -1
        assert d[f"{head}_top3"] == pytest.approx(1.0)  # top-3 sets are disjoint
    assert d["cvd_shares_tv"] == pytest.approx(0.0)  # shares were left identical


def test_features_a_head_cannot_use_are_ignored(importance):
    """Attribution is exactly 0 for unused features in every model; they must not count as agreement."""
    a = make_model("A", 0, importance, 0.0, 1)
    phi_b = a.phi.copy()
    phi_b[:, 0, :3] = a.phi[:, 0, 2::-1]  # shuffle the first three features of head 0 only
    b = ModelExplanations("B", 0, phi_b, a.shares)
    only_changed = [[0, 1, 2], list(range(N_FEATURES)), list(range(N_FEATURES))]
    d_small = pair_distances(a, b, only_changed)["diabetes_global_rank"]
    d_wide = pair_distances(a, b, ALL)["diabetes_global_rank"]
    assert d_small > d_wide > 0  # restricting to the features that changed shows the full disagreement


def test_top1_and_top3_hand_example():
    phi = np.zeros((2, len(HEADS), 4))
    phi[:, :, 0] = [[3, 3, 3], [3, 3, 3]]
    phi[:, :, 1] = 2
    phi[:, :, 2] = 1
    a = ModelExplanations("A", 0, phi, np.full((2, 3), 1 / 3))
    swapped = phi.copy()
    swapped[0, :, [0, 3]] = swapped[0, :, [3, 0]]  # patient 0: biggest driver moves to feature 3
    b = ModelExplanations("B", 0, swapped, np.full((2, 3), 1 / 3))
    d = pair_distances(a, b, [list(range(4))] * 3)
    assert d["cvd_top1"] == pytest.approx(0.5)  # one of two patients keeps the same top driver


def test_distance_matrices_are_symmetric_with_zero_diagonal(importance):
    models = [make_model(w, k, importance, 0.5, 10 * i + k) for i, w in enumerate("AB") for k in range(2)]
    mats = distance_matrices(models, ALL)
    for name, m in mats.items():
        assert m.shape == (4, 4), name
        assert np.allclose(m, m.T), name
        assert np.allclose(np.diag(m), 0), name


def test_pair_indices_counts():
    within, cross = pair_indices(["A", "A", "A", "B", "B", "C"])
    assert len(within) == 3 + 1 and len(cross) == 15 - 4
    assert all(i < j for i, j in within + cross)


def _models(importances: dict[str, np.ndarray], per_window: int, noise: float) -> list[ModelExplanations]:
    out = []
    for w_i, (w, imp) in enumerate(importances.items()):
        for k in range(per_window):
            out.append(make_model(w, k, imp, noise, 1000 * w_i + k))
    return out


def test_permutation_test_detects_injected_drift(importance):
    rng = np.random.default_rng(7)
    drifted = {w: importance[:, rng.permutation(N_FEATURES)] for w in "ABC"}  # a different ranking per window
    models = _models(drifted, per_window=4, noise=0.5)
    dist = distance_matrices(models, ALL)["cvd_global_rank"]
    windows = [m.window for m in models]
    assert drift_statistic(dist, windows) > 0.3
    assert permutation_p_value(dist, windows, n_perm=2000, seed=1) < 0.01


def test_permutation_test_is_quiet_when_nothing_changed(importance):
    same = {w: importance for w in "ABC"}  # identical importance everywhere; only the noise differs
    models = _models(same, per_window=4, noise=1.0)
    windows = [m.window for m in models]
    for name, dist in distance_matrices(models, ALL).items():
        p = permutation_p_value(dist, windows, n_perm=2000, seed=1)
        assert p > 0.01, f"{name}: p={p} on data with no window effect"


def test_permutation_p_value_is_deterministic_for_a_seed(importance):
    models = _models({w: importance for w in "AB"}, per_window=3, noise=1.0)
    dist = distance_matrices(models, ALL)["diabetes_patient_rank"]
    windows = [m.window for m in models]
    assert permutation_p_value(dist, windows, 500, 3) == permutation_p_value(dist, windows, 500, 3)


def test_summarize_reports_each_window_pair_and_gap(importance):
    imps = {"A": importance, "B": importance, "C": importance[:, ::-1].copy()}  # C is the odd one out
    models = _models(imps, per_window=3, noise=0.3)
    windows = [m.window for m in models]
    s = summarize(distance_matrices(models, ALL)["cvd_global_rank"], windows, ["A", "B", "C"], n_perm=300)
    assert set(s["by_window_pair"]) == {"A-B", "A-C", "B-C"}
    by = s["by_window_pair"]
    assert by["A-C"] > by["A-B"] and by["B-C"] > by["A-B"]
    assert s["n_within_pairs"] == 9 and s["n_cross_pairs"] == 27


def test_global_importance_is_mean_abs():
    phi = np.array([[1.0, -2.0], [-3.0, 2.0]])
    assert np.allclose(global_importance(phi), [2.0, 2.0])


def test_disjoint_replicates_share_no_rows_and_have_equal_size():
    chunks = [training_sample(1000, 250, seed=5, replicate=k, disjoint=True) for k in range(4)]
    assert all(len(c) == 250 for c in chunks)
    assert len(set().union(*map(set, chunks))) == 1000  # 4 x 250 covers every row exactly once
    for i in range(4):
        for j in range(i + 1, 4):
            assert not set(chunks[i]) & set(chunks[j])


def test_default_replicates_overlap_by_about_their_sampling_fraction():
    a = training_sample(4000, 2000, seed=5, replicate=0, disjoint=False)
    b = training_sample(4000, 2000, seed=5, replicate=1, disjoint=False)
    shared = len(set(a) & set(b)) / 2000
    assert 0.45 < shared < 0.55  # two 50% subsamples share ~half of each other's rows


def test_training_sample_is_deterministic_sorted_and_in_range():
    for disjoint in (True, False):
        a = training_sample(500, 100, seed=9, replicate=2, disjoint=disjoint)
        assert np.array_equal(a, training_sample(500, 100, seed=9, replicate=2, disjoint=disjoint))
        assert np.all(np.diff(a) > 0) and a.min() >= 0 and a.max() < 500


def test_training_sample_rejects_impossible_requests():
    with pytest.raises(ValueError):
        training_sample(1000, 250, seed=1, replicate=4, disjoint=True)  # a fifth 250-row chunk does not exist
    with pytest.raises(ValueError):
        training_sample(100, 101, seed=1, replicate=0, disjoint=False)
    with pytest.raises(ValueError):
        training_sample(100, 0, seed=1, replicate=0, disjoint=False)
