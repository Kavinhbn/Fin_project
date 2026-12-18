"""Class-conditional split/cross-conformal prediction sets for each disease, with abstention.

For every disease and class c in {0, 1} the nonconformity score of a calibration example with
true class c is 1 - p(c). The threshold q_c is the ceil((n_c + 1)(1 - alpha)) / n_c empirical
quantile of those scores. A class enters a patient's prediction set when 1 - p(c) <= q_c.
  {1}   -> confident positive     {0}   -> confident negative
  {0,1} -> UNCERTAIN (abstain)    {}    -> atypical patient (model doubts both classes)
Per-label coverage of true classes is >= 1 - alpha under exchangeability. Joint coverage over
the three labels is >= 1 - 3*alpha (Bonferroni). Calibration scores come from the model's
out-of-fold predictions (cross-conformal), so no data is thrown away; coverage under a
temporal shift is measured empirically on the held-out cycle instead of assumed.

Temporal shift: NHANES adults get older and sicker over the years, so a later cycle is not exchangeable with the
calibration cycles and plain calibration under-covers the negatives (measured: 0.87 for diabetes and CVD on 2017-18).
`covariate_shift_weights` estimates the density ratio w(x) = p_target(x) / p_calibration(x) from the FEATURES of the
newest cycle alone (no labels), and `ConformalSets.fit(..., weights=...)` then uses the weighted quantile of
Tibshirani et al. (2019, "Conformal prediction under covariate shift"), which restores coverage when only the
distribution of x changes. Labels of the target cycle are used only to report coverage, never to calibrate.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

from common.config import SEED, TARGETS


def weighted_threshold(scores: np.ndarray, weights: np.ndarray, new_weight: float, alpha: float) -> float:
    """Smallest score s with sum(w[score <= s]) / (sum(w) + new_weight) >= 1 - alpha (weighted conformal quantile).

    With equal weights and new_weight = w this is the usual ceil((n + 1)(1 - alpha))-th smallest score. If the
    weights cannot reach the level, the largest score is returned (never infinity), like the unweighted rule.
    """
    order = np.argsort(scores)
    s, w = scores[order], weights[order]
    cum = np.cumsum(w) / (w.sum() + new_weight)
    idx = int(np.searchsorted(cum, (1 - alpha) - 1e-12, side="left"))
    return float(s[min(idx, len(s) - 1)])


def covariate_shift_weights(X_source: pd.DataFrame, X_target: pd.DataFrame, clip: float = 10.0,
                            seed: int = SEED) -> tuple[np.ndarray, float]:
    """Label-free importance weights w(x) = p_target(x) / p_source(x) for the calibration rows.

    A small gradient-boosted domain classifier tells source rows from target rows using the features only; its
    cross-fitted odds give the density ratio. Weights are clipped to [1/clip, clip] and rescaled to mean 1 over the
    source rows; the second return value is the same-scale mean weight of the target rows (the weight of the
    future test point in the weighted quantile). Both frames must have the same columns.
    """
    X = pd.concat([X_source, X_target], ignore_index=True)
    y = np.r_[np.zeros(len(X_source)), np.ones(len(X_target))]
    clf = XGBClassifier(n_estimators=120, max_depth=3, learning_rate=0.08, subsample=0.8, min_child_weight=20,
                        random_state=seed, n_jobs=8)
    p = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
    ratio = (p / (1 - p + 1e-9)) * (len(X_source) / len(X_target))
    w_source = np.clip(ratio[: len(X_source)], 1 / clip, clip)
    w_target = np.clip(ratio[len(X_source):], 1 / clip, clip)
    scale = float(w_source.mean())
    return w_source / scale, float(w_target.mean() / scale)


class ConformalSets:
    def __init__(self, alpha: float = 0.1) -> None:
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = alpha
        self.q_: dict[str, dict[int, float]] = {}
        self.weighted_ = False
        self.effective_n_: float | None = None

    def fit(self, P: pd.DataFrame, Y: pd.DataFrame, weights: np.ndarray | None = None,
            new_weight: float = 1.0) -> ConformalSets:
        """Calibrate on out-of-fold probabilities `P` and true labels `Y`.

        `weights` (one per row, from `covariate_shift_weights`) re-targets the calibration to a shifted population;
        `new_weight` is the weight of the future test point. Without weights this is plain cross-conformal.
        """
        self.weighted_ = weights is not None
        if weights is not None:
            self.effective_n_ = float(weights.sum() ** 2 / (weights ** 2).sum())
        for t in TARGETS:
            p, y = P[t].to_numpy(), Y[t].to_numpy().astype(int)
            self.q_[t] = {}
            for c in (0, 1):
                # nonconformity = 1 - p(true class); p(1)=p, p(0)=1-p
                scores = (1 - p[y == 1]) if c == 1 else p[y == 0]
                n = len(scores)
                if n == 0:
                    raise ValueError(f"no calibration examples for {t} class {c}")
                if weights is not None:
                    self.q_[t][c] = weighted_threshold(scores, weights[y == c], new_weight, self.alpha)
                    continue
                rank = min(n, math.ceil((n + 1) * (1 - self.alpha)))
                self.q_[t][c] = float(np.sort(scores)[rank - 1])
        return self

    def sets(self, P: pd.DataFrame) -> dict[str, np.ndarray]:
        """Boolean array per disease with shape (n, 2): membership of class 0 and class 1."""
        if not self.q_:
            raise RuntimeError("ConformalSets is not fitted")
        out: dict[str, np.ndarray] = {}
        for t in TARGETS:
            p1 = P[t].to_numpy()
            in0 = p1 <= self.q_[t][0]  # 1 - p(class 0) = p1
            in1 = (1 - p1) <= self.q_[t][1]
            out[t] = np.column_stack([in0, in1])
        return out

    def is_uncertain(self, P: pd.DataFrame) -> dict[str, np.ndarray]:
        s = self.sets(P)
        return {t: np.asarray(s[t].all(axis=1)) for t in TARGETS}

    def evaluate(self, P: pd.DataFrame, Y: pd.DataFrame) -> dict[str, object]:
        """Empirical coverage, set sizes and abstention rate on held-out data."""
        s = self.sets(P)
        covered = {}
        for t in TARGETS:
            y = Y[t].to_numpy().astype(int)
            covered[t] = s[t][np.arange(len(y)), y]
        joint = np.column_stack([covered[t] for t in TARGETS]).all(axis=1)
        return {
            "calibration": {"weighted_for_covariate_shift": self.weighted_,
                            "effective_calibration_size": self.effective_n_},
            "alpha": self.alpha,
            "target_per_label": 1 - self.alpha,
            "target_joint_bonferroni": max(0.0, 1 - len(TARGETS) * self.alpha),
            "coverage_per_label": {t: float(covered[t].mean()) for t in TARGETS},
            "coverage_joint": float(joint.mean()),
            "uncertain_rate": {t: float(s[t].all(axis=1).mean()) for t in TARGETS},
            "empty_rate": {t: float((~s[t].any(axis=1)).mean()) for t in TARGETS},
            "mean_set_size": {t: float(s[t].sum(axis=1).mean()) for t in TARGETS},
        }
