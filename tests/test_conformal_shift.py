"""Weighted conformal prediction under covariate shift: the quantile rule, the label-free weights, and a simulation."""
import math

import numpy as np
import pandas as pd
import pytest

from common.config import TARGETS
from models.conformal import ConformalSets, covariate_shift_weights, weighted_threshold


def test_equal_weights_reproduce_the_plain_conformal_quantile():
    rng = np.random.default_rng(0)
    scores = rng.uniform(size=500)
    plain = np.sort(scores)[math.ceil(501 * 0.9) - 1]
    assert weighted_threshold(scores, np.ones(500), 1.0, 0.1) == pytest.approx(plain)


def test_weights_move_the_threshold_toward_the_upweighted_scores():
    scores = np.linspace(0, 1, 1000)
    flat = weighted_threshold(scores, np.ones(1000), 1.0, 0.1)
    toward_high = weighted_threshold(scores, np.where(scores > 0.5, 3.0, 1.0), 3.0, 0.1)
    toward_low = weighted_threshold(scores, np.where(scores > 0.5, 0.2, 1.0), 1.0, 0.1)
    assert toward_low < flat < toward_high or toward_low < flat <= toward_high
    assert 0 <= weighted_threshold(scores, np.ones(1000), 1.0, 0.0001) <= 1  # unreachable level: largest score, not inf


def _frame(mean_age: float, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"age": rng.normal(mean_age, 1.0, n), "noise": rng.normal(0, 1, n)})


def test_covariate_shift_weights_are_mean_one_bounded_and_point_at_the_target():
    source, target = _frame(0.0, 3000, 1), _frame(0.8, 3000, 2)
    w, w_new = covariate_shift_weights(source, target, clip=10.0)
    assert w.mean() == pytest.approx(1.0) and np.isfinite(w).all()
    assert w.max() / w.min() <= 100.0 + 1e-6  # clipped to [1/clip, clip] before rescaling, so the spread is at most clip^2
    older = source["age"].to_numpy() > 1.0
    assert w[older].mean() > 1.5 * w[~older].mean()  # source rows that look like the target count for more
    assert w_new > 1.0  # the target population is the heavier one under the source-calibrated scale
    same, same_new = covariate_shift_weights(_frame(0.0, 3000, 3), _frame(0.0, 3000, 4))
    assert same.std() < 0.35 and abs(same_new - 1.0) < 0.15  # no shift -> weights stay near 1


def test_weighted_calibration_restores_coverage_under_a_covariate_shift():
    rng = np.random.default_rng(7)

    def draw(mean: float, n: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        x = rng.normal(mean, 1.0, n)
        p_true = 1 / (1 + np.exp(-(1.5 * x - 0.5)))
        y = (rng.uniform(size=n) < p_true).astype(int)
        frame = pd.DataFrame({"x": x})
        score = pd.DataFrame({t: np.clip(p_true + rng.normal(0, 0.05, n), 0.001, 0.999) for t in TARGETS})
        return frame, score, pd.DataFrame({t: y for t in TARGETS})

    x_cal, p_cal, y_cal = draw(0.0, 20000)
    x_new, p_new, y_new = draw(0.9, 20000)
    plain = ConformalSets(0.1).fit(p_cal, y_cal)
    w, w_new = covariate_shift_weights(x_cal, x_new)
    weighted = ConformalSets(0.1).fit(p_cal, y_cal, w, w_new)
    cov_plain = np.mean(list(plain.evaluate(p_new, y_new)["coverage_per_label"].values()))
    cov_weighted = np.mean(list(weighted.evaluate(p_new, y_new)["coverage_per_label"].values()))
    assert abs(cov_weighted - 0.9) < abs(cov_plain - 0.9)  # closer to the target than plain calibration
    assert cov_weighted > 0.88
    report = weighted.evaluate(p_new, y_new)
    assert report["calibration"]["weighted_for_covariate_shift"] is True
    assert 0 < report["calibration"]["effective_calibration_size"] < 20000
