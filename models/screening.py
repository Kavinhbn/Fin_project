"""Screening model: the chance that an adult who does NOT know they are ill has diabetes or high blood pressure (found by measurement).

Trained only on NHANES 2005-2016 adults who did not report a diagnosis (protocol: paper/PROTOCOL_SCREENING_MODEL.md). In tests it ranks
such adults better than the main model (diabetes +0.022, hypertension +0.029 AUROC on 2005-2016 and again on 2017-18). It uses the strict
inputs of each head (no glucose/HbA1c for diabetes, no blood pressure for hypertension) and gives NO "uncertain" flag: no conformal
sets were built for it. Probabilities are isotonic-calibrated on out-of-fold predictions.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from common.config import SEED
from data_preprocessing.features import select_features
from models.cascade import xgb_factory

SCREENING_DISEASES: tuple[str, ...] = ("diabetes", "hypertension")


def knows_diagnosis(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Adults who already know they have the disease (doctor told them, or insulin/pills for diabetes, or BP medicine)."""
    return {"diabetes": (df["DIQ010"] == 1) | (df["DIQ050"] == 1) | (df["DIQ070"] == 1),
            "hypertension": (df["BPQ020"] == 1) | (df["BPQ040A"] == 1)}


class ScreeningModel:
    """One calibrated XGBoost per disease, fitted only on adults who do not know they have that disease."""

    def __init__(self) -> None:
        self.estimators_: dict[str, Any] = {}
        self.columns_: dict[str, list[str]] = {}
        self.calibrators_: dict[str, IsotonicRegression] = {}

    def fit(self, df: pd.DataFrame, params: dict, folds: int = 5) -> ScreeningModel:
        known = knows_diagnosis(df)
        for d in SCREENING_DISEASES:
            keep = ~known[d].to_numpy()
            cols = [c for c in select_features(d, "strict") if c in df.columns]
            X, y = df.loc[keep, cols], df.loc[keep, d].astype(int)
            est = xgb_factory(params)()
            cv = StratifiedKFold(folds, shuffle=True, random_state=SEED)
            raw = cross_val_predict(clone(est), X, y, cv=cv, method="predict_proba")[:, 1]
            self.calibrators_[d] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw, y)
            self.estimators_[d] = est.fit(X, y)
            self.columns_[d] = cols
        return self

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        """Calibrated probability of a measured (so far undiagnosed) disease, per disease, for adults who do not know they have it."""
        out = {}
        for d in SCREENING_DISEASES:
            raw = self.estimators_[d].predict_proba(X[self.columns_[d]])[:, 1]
            out[d] = np.asarray(self.calibrators_[d].predict(raw))
        return pd.DataFrame(out, index=X.index)
