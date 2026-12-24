r"""Group statistics and paired-samples t-test over 30 disjoint folds of the 2017-18 test adults (paper/PROTOCOL_FOLD_TTEST.md).

Group 1 = logistic regression, Group 2 = shipped strict cascade, plus independent XGBoost. Writes reports/fold_ttest_<stamp>.json.
Changes no model. Refuses to overwrite --out.
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import _bootstrap  # noqa: F401  (repo root on sys.path)
import joblib
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common.config import SEED, TARGETS, set_global_seed
from data_preprocessing.nhanes import build_dataset
from models.cascade import IndependentModel, xgb_factory
from models.train import lr_factory, split

ROOT = Path(__file__).resolve().parents[1]
FOLDS = 30


def group_stats(v: np.ndarray) -> dict:
    return {"n": len(v), "mean": float(v.mean()), "sd": float(v.std(ddof=1)), "variance": float(v.var(ddof=1)),
            "std_error": float(v.std(ddof=1) / np.sqrt(len(v)))}


def paired_t(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired-samples t-test of a minus b, as SPSS reports it."""
    d = a - b
    t, p = stats.ttest_rel(a, b)
    se = d.std(ddof=1) / np.sqrt(len(d))
    half = stats.t.ppf(0.975, len(d) - 1) * se
    return {"pairs": len(d), "mean_difference": float(d.mean()), "sd_difference": float(d.std(ddof=1)), "std_error": float(se),
            "ci95": [float(d.mean() - half), float(d.mean() + half)], "t": float(t), "df": len(d) - 1, "p_two_tailed": float(p),
            "folds_where_first_is_higher": int((d > 0).sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    started = datetime.now(timezone.utc)
    out = args.out or ROOT / "reports" / f"fold_ttest_{started:%Y%m%d_%H%M%S}.json"
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    logging.disable(logging.WARNING)
    set_global_seed()
    params = {k: v for k, v in json.loads((ROOT / "reports" / "best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    train, test = split(build_dataset(ROOT / "data" / "raw"))
    Ytr = train[list(TARGETS)].astype(int)
    preds = {"Group 1: logistic regression": IndependentModel(lr_factory, "strict", calibrate=False).fit(train, Ytr).predict_proba(test),
             "Independent XGBoost": IndependentModel(xgb_factory(params), "strict").fit(train, Ytr).predict_proba(test),
             "Group 2: cascade (proposed)": joblib.load(ROOT / "models" / "artifacts" / "strict" / "bundle.joblib")["model"].predict_proba(test)}
    Y = test[list(TARGETS)].astype(int).reset_index(drop=True)
    preds = {k: v.reset_index(drop=True) for k, v in preds.items()}
    folds = list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(Y, Y["cvd"]))
    per_fold = {k: np.array([np.mean([roc_auc_score(Y[d].iloc[idx], P[d].iloc[idx]) for d in TARGETS]) for _, idx in folds])
                for k, P in preds.items()}
    per_disease = {k: {d: [float(roc_auc_score(Y[d].iloc[idx], P[d].iloc[idx])) for _, idx in folds] for d in TARGETS} for k, P in preds.items()}
    g1, g2, xg = (per_fold["Group 1: logistic regression"], per_fold["Group 2: cascade (proposed)"], per_fold["Independent XGBoost"])
    res = {"group_statistics": {k: group_stats(v) for k, v in per_fold.items()},
           "primary_group2_minus_group1": paired_t(g2, g1), "secondary_cascade_minus_independent_xgboost": paired_t(g2, xg),
           "fold_sizes": [len(idx) for _, idx in folds], "fold_cvd_cases": [int(Y["cvd"].iloc[idx].sum()) for _, idx in folds],
           "per_fold_macro_auroc": {k: [float(x) for x in v] for k, v in per_fold.items()}, "per_fold_per_disease": per_disease}
    for k, v in res["group_statistics"].items():
        print(f"{k:32s} N {v['n']}  mean {v['mean']:.4f}  SD {v['sd']:.4f}  variance {v['variance']:.6f}")
    for name in ("primary_group2_minus_group1", "secondary_cascade_minus_independent_xgboost"):
        r = res[name]
        print(f"{name}: mean d {r['mean_difference']:+.4f} (SD {r['sd_difference']:.4f}, SE {r['std_error']:.4f}, 95% CI "
              f"{r['ci95'][0]:+.4f} to {r['ci95'][1]:+.4f}) t {r['t']:.3f} df {r['df']} p {r['p_two_tailed']:.2e}; higher in "
              f"{r['folds_where_first_is_higher']}/30 folds")
    out.write_text(json.dumps({"run_at": started.isoformat(timespec="seconds"), "protocol": "paper/PROTOCOL_FOLD_TTEST.md", "folds": FOLDS,
                               "seed": SEED, "n_test": len(Y), "results": res}, indent=1), encoding="utf-8")
    print(f"written {out}")


if __name__ == "__main__":
    main()
