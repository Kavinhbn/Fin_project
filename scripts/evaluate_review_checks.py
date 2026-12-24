"""Checks asked for by the outside review of the paper (2026-12-24), on the 2017-2018 test cycle. Analysis only.

Nothing here changes a model or a cut-off value: the shipped strict bundle is loaded as it is, and the comparison
models are refitted exactly as in `models/train.py`.

1. Where each positive label comes from: a known diagnosis or medicine, or a measurement only; and how many
   negatives have no label-defining measurement at all.
2. AUROC per disease for the cascade, independent XGBoost and logistic regression, with paired bootstrap
   differences (1,000 resamples of adults, seed 42, the same draws for every model, as in the paper).
3. Conformal sets of the original version and of the version in use (blank-aware + 60+): coverage among true
   positives and among true negatives, the share of definite answers, and empty sets. The version in use is scored
   as in Table 8 (every adult with the no-blank cut-off values, "S0") and as in the app (each adult's own blank
   groups).
4. Effective size (Kish) of the weighted calibration adults per disease and class.

Usage: python scripts/evaluate_review_checks.py --out reports/review_checks_<stamp>.json   (refuses to overwrite)
"""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401  (repo root on sys.path)
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common.config import SEED, TARGETS
from data_preprocessing.features import select_features
from data_preprocessing.nhanes import build_dataset
from models.cascade import IndependentModel, xgb_factory
from models.conformal import covariate_shift_weights
from models.conformal_masked import GROUPS, pattern_of_row
from models.train import lr_factory

TEST_CYCLE = "J"
BOOT = 1000


def label_sources(df: pd.DataFrame) -> dict[str, Any]:
    yes = lambda c: df[c].eq(1)
    known = {"diabetes": yes("DIQ010") | yes("DIQ050") | yes("DIQ070"), "hypertension": yes("BPQ020") | yes("BPQ040A")}
    unmeasured = {"diabetes": df["LBXGH"].isna() & df["LBXGLU"].isna(),
                  "hypertension": df["SBP_MEAN"].isna() & df["DBP_MEAN"].isna()}
    out: dict[str, Any] = {}
    for name, rows in (("train", df["CYCLE"] != TEST_CYCLE), ("test", df["CYCLE"] == TEST_CYCLE)):
        d = df[rows]
        r: dict[str, Any] = {"n": len(d), "fasting_glucose_measured": float(d["LBXGLU"].notna().mean()),
                             "hba1c_measured": float(d["LBXGH"].notna().mean())}
        for t in ("diabetes", "hypertension"):
            pos = d[t] == 1
            r[t] = {"positives": int(pos.sum()), "known_share": float((pos & known[t][rows]).sum() / pos.sum()),
                    "negatives_unmeasured_share_of_adults": float(((d[t] == 0) & unmeasured[t][rows]).mean())}
        out[name] = r
    return out


def per_disease(test: pd.DataFrame, P: dict[str, pd.DataFrame]) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    draws = [rng.integers(0, len(test), len(test)) for _ in range(BOOT)]
    out: dict[str, Any] = {}
    for t in [*TARGETS, "macro"]:
        def auc(name: str, idx: np.ndarray | None = None, t: str = t) -> float:
            ts = list(TARGETS) if t == "macro" else [t]
            vals = []
            for d in ts:
                y, p = test[d].to_numpy(), P[name][d].to_numpy()
                if idx is not None:
                    y, p = y[idx], p[idx]
                vals.append(roc_auc_score(y, p))
            return float(np.mean(vals))
        point = {n: auc(n) for n in P}
        diffs: dict[str, list[float]] = {"cascade_minus_independent_xgboost": [], "cascade_minus_logistic": []}
        for idx in draws:
            c = auc("cascade", idx)
            diffs["cascade_minus_independent_xgboost"].append(c - auc("independent_xgboost", idx))
            diffs["cascade_minus_logistic"].append(c - auc("logistic", idx))
        out[t] = {"auroc": point, **{k: {"difference": point["cascade"] - point[k.split("_minus_")[1]],
                                         "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
                                     for k, v in diffs.items()}}
    return out


def set_summary(sets: dict[str, np.ndarray], Y: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for t in TARGETS:
        s, y = sets[t], Y[t].to_numpy().astype(int)
        size, covered = s.sum(axis=1), s[np.arange(len(y)), y]
        one, zero = ~s[:, 0] & s[:, 1], s[:, 0] & ~s[:, 1]
        out[t] = {"coverage": float(covered.mean()), "coverage_true_positives": float(covered[y == 1].mean()),
                  "coverage_true_negatives": float(covered[y == 0].mean()), "share_empty": float((size == 0).mean()),
                  "share_definite_1": float(one.mean()), "share_definite_0": float(zero.mean()),
                  "share_uncertain": float((size == 2).mean()), "true_positives_given_definite_1": float(one[y == 1].mean())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; write a new file")
    bundle = joblib.load("models/artifacts/strict/bundle.joblib")
    df = build_dataset()
    train = df[df["CYCLE"] != TEST_CYCLE].reset_index(drop=True)
    test = df[df["CYCLE"] == TEST_CYCLE].reset_index(drop=True)
    Ytr, Yte = train[list(TARGETS)].astype(int), test[list(TARGETS)].astype(int)
    params = {k: v for k, v in json.loads(Path("reports/best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    cascade = bundle["model"]
    P = {"cascade": cascade.predict_proba(test),
         "independent_xgboost": IndependentModel(xgb_factory(params), "strict").fit(train, Ytr).predict_proba(test),
         "logistic": IndependentModel(lr_factory, "strict", calibrate=False).fit(train, Ytr).predict_proba(test)}
    same = {t: bool(np.allclose(P["cascade"][t], P["independent_xgboost"][t])) for t in ("diabetes", "hypertension")}

    masked, age = bundle["conformal_masked"], test["RIDAGEYR"].to_numpy()
    cols = sorted({c for g in GROUPS.values() for c in g})
    patterns = np.array([pattern_of_row(r) for r in test[cols].to_dict("records")])
    own = {t: np.zeros((len(test), 2), dtype=bool) for t in TARGETS}
    for pat in np.unique(patterns):
        idx = np.where(patterns == pat)[0]
        s = masked.sets(P["cascade"].iloc[idx], int(pat), age[idx])
        for t in TARGETS:
            own[t][idx] = s[t]

    used = sorted({c for t in TARGETS for c in select_features(t, "strict")} & set(train.columns))
    w, w_new = covariate_shift_weights(train[used], test[used])
    neff = lambda x: float(x.sum() ** 2 / (x ** 2).sum())
    report = {
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"), "test_cycle": TEST_CYCLE, "bootstrap_resamples": BOOT,
        "label_sources": label_sources(df),
        "per_disease": per_disease(test, P), "first_stage_models_identical": same,
        "conformal": {"original": set_summary(bundle["conformal"].sets(P["cascade"]), Yte),
                      "in_use_no_blank_cutoffs_S0": set_summary(masked.sets(P["cascade"], 0, age), Yte),
                      "in_use_own_blank_groups": set_summary(own, Yte),
                      "test_adults_with_no_blank_group": int((patterns == 0).sum())},
        "effective_size": {"all": neff(w), "new_adult_weight": w_new,
                           **{f"{t}_{c}": {"n": int((Ytr[t] == c).sum()), "n_eff": neff(w[(Ytr[t] == c).to_numpy()])}
                              for t in TARGETS for c in (0, 1)}},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
