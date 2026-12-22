"""Conformal sets that know which inputs are blank, and treat adults aged 60 and over separately.

Why (protocol: paper/PROTOCOL_MASK_AWARE_CONFORMAL.md): thresholds calibrated on complete records under-cover when inputs
are left blank (paper Table 22). Following the missing-data-augmentation idea of Zaffran, Dieuleveut, Josse and Romano
(ICML 2023, arXiv 2306.02732), the calibration rows are scored with the SAME inputs blanked as the patient, so each pattern
of blanks has its own thresholds. The guarantee needs the pattern to be unrelated to the outcome; this is an assumption,
not something the code can check. Separately, diabetes and CVD get thresholds calibrated on the adults aged 60 and over
alone, used only for those adults ("60+ only" rule of scripts/analyze_screening_reliability.py); every other adult keeps the
thresholds calibrated on all adults. (Recalibrating the under-60 adults on their own as well lowers the coverage of the
40-59 group; see Amendment 1 of the protocol.)

The model's probabilities are not touched: only the thresholds that turn a probability into a set change.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from common.config import TARGETS
from models.conformal import weighted_threshold

# Eight groups of inputs that clinics tend to leave blank together. Bit i of a pattern is 1 when group i is blank.
GROUPS: dict[str, list[str]] = {
    "urine": ["ACR"],
    "blood count": ["LBXWBCSI", "LBXHGB", "LBXPLTSI", "LBXRDW"],
    "blood chemistry": ["LBXSCR", "LBXSUA", "LBXSATSI", "LBXSASSI", "LBXSGTSI", "LBXSAL", "LBXSBU"],
    "family history and pulse": ["FAM_HEART_ATTACK", "FAM_DIABETES", "BPXPLS"],
    "glucose and HbA1c": ["LBXGH", "LBXGLU"],
    "lipids": ["LBXTC", "LBDHDD", "LBDLDL", "LBXTR"],
    "blood pressure": ["SBP_MEAN", "DBP_MEAN"],
    "smoking, ethnicity, education, income, activity": ["SMOKER", "RIDRETH1", "EDUCATION", "INCOME_RATIO", "VIGOROUS_ACTIVITY"],
}
GROUP_NAMES = list(GROUPS)
N_PATTERNS = 2 ** len(GROUPS)
AGE_CUT = 60
AGE_DISEASES = ("diabetes", "cvd")   # hypertension failed the 60+ rule and keeps one cell


def pattern_of(blank_groups: Iterable[str]) -> int:
    """Pattern number for the named blank groups."""
    names = set(blank_groups)
    unknown = names - set(GROUP_NAMES)
    if unknown:
        raise KeyError(f"unknown input group(s): {sorted(unknown)}")
    return sum(1 << i for i, g in enumerate(GROUP_NAMES) if g in names)


def blank_groups(pattern: int) -> list[str]:
    return [g for i, g in enumerate(GROUP_NAMES) if pattern >> i & 1]


def pattern_columns(pattern: int) -> list[str]:
    return [c for g in blank_groups(pattern) for c in GROUPS[g]]


def mask_frame(X: pd.DataFrame, pattern: int) -> pd.DataFrame:
    """Copy of X with the inputs of the blank groups set to missing (columns that are not in X are ignored)."""
    out = X.copy()
    for c in pattern_columns(pattern):
        if c in out.columns:
            out[c] = np.nan
    return out


def pattern_of_row(row: Mapping[str, object]) -> int:
    """Pattern of one patient: a group is blank only when ALL of its inputs are missing (partly filled groups count as present)."""
    def missing(v: object) -> bool:
        return v is None or (isinstance(v, float) and np.isnan(v))
    return sum(1 << i for i, g in enumerate(GROUP_NAMES) if all(missing(row.get(c)) for c in GROUPS[g]))


class MaskedConformal:
    """Class-conditional weighted conformal thresholds per pattern of blanks (and per age cell for diabetes and CVD)."""

    def __init__(self, alpha: float = 0.1, use_age: bool = True) -> None:
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha, self.use_age = alpha, use_age
        self.q_: dict[int, dict[str, dict[tuple[int, int], float]]] = {}

    def _cell(self, t: str, age: np.ndarray) -> np.ndarray:
        if self.use_age and t in AGE_DISEASES:
            return (age >= AGE_CUT).astype(int)
        return np.zeros(len(age), dtype=int)

    def fit(self, scores_by_pattern: Mapping[int, np.ndarray], Y: pd.DataFrame, age: np.ndarray,
            weights: np.ndarray | None, new_weight: float = 1.0) -> MaskedConformal:
        """`scores_by_pattern[p]` holds the cross-fitted probabilities of the calibration rows scored with pattern p blank, shape (n, 3)."""
        w = np.ones(len(age)) if weights is None else weights
        for pattern, P in scores_by_pattern.items():
            self.q_[pattern] = {}
            for j, t in enumerate(TARGETS):
                p, y, cell = P[:, j], Y[t].to_numpy().astype(int), self._cell(t, age)
                self.q_[pattern][t] = {}
                for k in np.unique(cell):
                    rows = cell == k if k == 1 else np.ones(len(cell), dtype=bool)   # cell 1 = adults 60+ only; cell 0 = ALL adults
                    for c in (0, 1):
                        sel = rows & (y == c)
                        if not sel.any():
                            raise ValueError(f"no calibration rows for {t}, class {c}, cell {k}, pattern {pattern}")
                        s = (1 - p[sel]) if c == 1 else p[sel]
                        self.q_[pattern][t][(int(k), c)] = weighted_threshold(s, w[sel], new_weight, self.alpha)
        return self

    def sets(self, P: pd.DataFrame, pattern: int, age: np.ndarray) -> dict[str, np.ndarray]:
        """Boolean array per disease, shape (n, 2): membership of class 0 and class 1, for patients who all have this pattern."""
        if pattern not in self.q_:
            raise KeyError(f"pattern {pattern} ({blank_groups(pattern)}) was not calibrated")
        out: dict[str, np.ndarray] = {}
        for t in TARGETS:
            p1, cell = P[t].to_numpy(), self._cell(t, age)
            q0 = np.array([self.q_[pattern][t][(int(k), 0)] for k in cell])
            q1 = np.array([self.q_[pattern][t][(int(k), 1)] for k in cell])
            out[t] = np.column_stack([p1 <= q0, (1 - p1) <= q1])
        return out

    def is_uncertain(self, P: pd.DataFrame, pattern: int, age: np.ndarray) -> dict[str, np.ndarray]:
        s = self.sets(P, pattern, age)
        return {t: np.asarray(s[t].all(axis=1)) for t in TARGETS}

    def covered(self, P: pd.DataFrame, Y: pd.DataFrame, pattern: int, age: np.ndarray) -> dict[str, np.ndarray]:
        s = self.sets(P, pattern, age)
        return {t: s[t][np.arange(len(Y)), Y[t].to_numpy().astype(int)] for t in TARGETS}
