"""Results by sex, age band and ethnicity on the 2017-2018 test cycle (outside review, TRIPOD+AI item on fairness).

Analysis only: the shipped strict cascade (Group 2) is loaded as it is and logistic regression (Group 1) is refitted as
in `models/train.py`. For each subgroup: number of adults, cases per disease, macro AUROC of both groups (mean of the
diseases that have at least 10 cases and 10 non-cases in the subgroup), the paired bootstrap difference (1,000
resamples of the subgroup's adults, seed 42), and the mean ECE of Group 2.

Usage: python scripts/evaluate_subgroups.py --out reports/subgroups_<stamp>.json   (refuses to overwrite)
"""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import _bootstrap  # noqa: F401  (repo root on sys.path)
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common.config import SEED, TARGETS
from data_preprocessing.nhanes import build_dataset
from models.cascade import IndependentModel
from models.evaluate import expected_calibration_error
from models.train import lr_factory

TEST_CYCLE = "J"
BOOT = 1000
MIN_CLASS = 10
ETHNICITY = {1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White", 4: "Non-Hispanic Black",
             5: "Other or multiracial"}


def subgroups(test: pd.DataFrame) -> dict[str, np.ndarray]:
    age = test["RIDAGEYR"]
    groups = {"Female": test["SEX_MALE"].eq(0), "Male": test["SEX_MALE"].eq(1),
              "Age 20-39": age.between(20, 39), "Age 40-59": age.between(40, 59), "Age 60 and above": age.ge(60)}
    groups.update({name: test["RIDRETH1"].eq(code) for code, name in ETHNICITY.items()})
    return {k: v.to_numpy() for k, v in groups.items()}


def macro(y: pd.DataFrame, p: pd.DataFrame, diseases: list[str], idx: np.ndarray) -> float:
    return float(np.mean([roc_auc_score(y[t].to_numpy()[idx], p[t].to_numpy()[idx]) for t in diseases]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; write a new file")
    df = build_dataset()
    train = df[df["CYCLE"] != TEST_CYCLE].reset_index(drop=True)
    test = df[df["CYCLE"] == TEST_CYCLE].reset_index(drop=True)
    Ytr, Yte = train[list(TARGETS)].astype(int), test[list(TARGETS)].astype(int)
    p2 = joblib.load("models/artifacts/strict/bundle.joblib")["model"].predict_proba(test)
    p1 = IndependentModel(lr_factory, "strict", calibrate=False).fit(train, Ytr).predict_proba(test)
    rng = np.random.default_rng(SEED)
    out = {}
    for name, mask in subgroups(test).items():
        rows = np.where(mask)[0]
        diseases = [t for t in TARGETS if min(Yte[t].to_numpy()[rows].sum(), (1 - Yte[t].to_numpy()[rows]).sum()) >= MIN_CLASS]
        g2, g1 = macro(Yte, p2, diseases, rows), macro(Yte, p1, diseases, rows)
        diffs = []
        for _ in range(BOOT):
            idx = rows[rng.integers(0, len(rows), len(rows))]
            if any(Yte[t].to_numpy()[idx].min() == Yte[t].to_numpy()[idx].max() for t in diseases):
                continue
            diffs.append(macro(Yte, p2, diseases, idx) - macro(Yte, p1, diseases, idx))
        ece = float(np.mean([expected_calibration_error(Yte[t].to_numpy()[rows], p2[t].to_numpy()[rows]) for t in diseases]))
        out[name] = {"n": len(rows), "cases": {t: int(Yte[t].to_numpy()[rows].sum()) for t in TARGETS},
                     "diseases_used": diseases, "macro_auroc_group2": g2, "macro_auroc_group1": g1,
                     "difference": g2 - g1, "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
                     "mean_ece_group2": ece}
    report = {"run_at": datetime.now(UTC).isoformat(timespec="seconds"), "test_cycle": TEST_CYCLE,
              "bootstrap_resamples": BOOT, "note": "unweighted; Group 2 = shipped strict cascade, Group 1 = logistic regression",
              "subgroups": out}
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
