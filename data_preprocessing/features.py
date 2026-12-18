"""Feature sets with explicit label-leakage control.

Diabetes and hypertension labels are defined from glucose/HbA1c and blood pressure, so
those measurements must not be inputs for the label they define. Two modes are supported:
`strict` (leakage removed, the honest result) and `full` (everything, for comparison).
"""
from __future__ import annotations

import pandas as pd

# The original inputs (the first published result, macro AUROC 0.824 in strict mode, also used the alcohol question).
CORE_FEATURES: list[str] = [
    "RIDAGEYR", "SEX_MALE", "BMXBMI",
    "LBXTC", "LBDHDD", "LBDLDL", "LBXTR",
    "SMOKER", "RIDRETH1", "EDUCATION", "INCOME_RATIO", "VIGOROUS_ACTIVITY",
]
# Removed: the alcohol question (ALQ101, "12+ drinks/year"). NHANES dropped it in the 2017-2018 test cycle, so every
# test patient had it missing; its effect could not be evaluated and the model's scores shifted for that reason alone.
# Dropping it left test AUROC unchanged (0.8564 with, 0.8570 without) and lets calibration be re-weighted to the test cycle.
# Extended inputs (all optional at prediction time): family history, pulse, routine blood chemistry
# (creatinine, uric acid, ALT, AST, GGT, albumin, BUN), blood count, urine albumin/creatinine ratio.
# None of them defines a label. Several (creatinine, albumin, ACR, uric acid) partly reflect organ
# damage from disease that is already present, so they help to detect CURRENT status; they are not
# pre-disease risk factors.
EXTENDED_FEATURES: list[str] = [
    "FAM_HEART_ATTACK", "FAM_DIABETES", "BPXPLS",
    "LBXSCR", "LBXSUA", "LBXSATSI", "LBXSASSI", "LBXSGTSI", "LBXSAL", "LBXSBU",
    "LBXWBCSI", "LBXHGB", "LBXPLTSI", "LBXRDW", "ACR",
]
BASE_FEATURES: list[str] = CORE_FEATURES + EXTENDED_FEATURES
GLUCOSE_FEATURES: list[str] = ["LBXGH", "LBXGLU"]
BP_FEATURES: list[str] = ["SBP_MEAN", "DBP_MEAN"]

# Columns that define a label (or are a near-copy of one) and must never be inputs in ANY mode that
# claims to be leakage-free: serum glucose from the chemistry panel (LBXSGL) is a near-copy of fasting
# glucose; DIQ*/BPQ020/BPQ040A/MCQ160* are the doctor-told / medication / disease answers the labels use.
NEVER_FEATURES: frozenset[str] = frozenset({
    "LBXSGL", "DIQ010", "DIQ050", "DIQ070", "DIQ160", "BPQ020", "BPQ040A",
    "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F",
})

# Features that define each label and must be excluded in strict mode.
LEAKY: dict[str, list[str]] = {
    "diabetes": GLUCOSE_FEATURES,
    "hypertension": BP_FEATURES,
    "cvd": [],
}


def select_features(target: str, mode: str = "strict") -> list[str]:
    """Return the feature columns allowed for `target`.

    Raises ValueError for an unknown target or mode.
    """
    if target not in LEAKY:
        raise ValueError(f"unknown target: {target!r}")
    if mode not in ("strict", "full"):
        raise ValueError(f"mode must be 'strict' or 'full', got {mode!r}")
    every = BASE_FEATURES + GLUCOSE_FEATURES + BP_FEATURES
    banned = set(LEAKY[target]) if mode == "strict" else set()
    return [c for c in every if c not in banned]


def assert_no_leakage(columns: list[str], target: str) -> None:
    """Raise if any label-defining column is present (guard for strict pipelines)."""
    bad = sorted(set(columns) & set(LEAKY[target]))
    if bad:
        raise ValueError(f"leakage: {bad} define '{target}' and cannot be features")


def frame_for(df: pd.DataFrame, target: str, mode: str = "strict") -> pd.DataFrame:
    """Subset df to the allowed feature columns that exist in df."""
    cols = [c for c in select_features(target, mode) if c in df.columns]
    return df[cols]
