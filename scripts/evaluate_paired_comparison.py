r"""PICO outcome with a paired test: is the cascade more accurate than the comparison models?

Fits every model in strict mode on the training cycles, predicts the held-out cycle once, then resamples test patients with
replacement (the SAME resamples for every model) and records the difference in macro AUROC, cascade minus comparator. A paired
bootstrap respects that all models are scored on the same patients, so the interval is much tighter than comparing two
separate confidence intervals.

Usage: .venv\Scripts\python scripts\evaluate_paired_comparison.py [--out reports/paired_comparison.json] [--boot 1000]
Refuses to overwrite an existing --out.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import _bootstrap  # noqa: F401  (repo root on sys.path)
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common.config import SEED, TARGETS, set_global_seed
from data_preprocessing.nhanes import TEST_CYCLE, build_dataset
from models.cascade import CascadeModel, IndependentModel, xgb_factory
from models.train import cb_factory, lgbm_factory, lr_factory, rf_factory, stack_ensemble

NAMES = {"logistic_regression": "Logistic regression", "random_forest": "Random forest", "lightgbm": "LightGBM",
         "catboost": "CatBoost", "xgboost_independent": "XGBoost, independent heads", "stacking_ensemble": "Stacking ensemble"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="reports/paired_comparison.json")
    parser.add_argument("--boot", type=int, default=1000)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists; refusing to overwrite (pass a new --out)")
    logging.disable(logging.WARNING)
    set_global_seed()
    df = build_dataset()
    train = df[df["CYCLE"] != TEST_CYCLE].reset_index(drop=True)
    test = df[df["CYCLE"] == TEST_CYCLE].reset_index(drop=True)
    ytr, yte = train[list(TARGETS)].astype(int), test[list(TARGETS)].astype(int)
    params = {k: v for k, v in json.loads(Path("reports/best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    xgb = xgb_factory(params)
    models = {
        "logistic_regression": IndependentModel(lr_factory, "strict", calibrate=False),
        "random_forest": IndependentModel(rf_factory, "strict"),
        "lightgbm": IndependentModel(lgbm_factory, "strict"),
        "catboost": IndependentModel(cb_factory, "strict"),
        "xgboost_independent": IndependentModel(xgb, "strict"),
        "xgboost_cascade": CascadeModel(xgb, "strict"),
    }
    preds: dict[str, pd.DataFrame] = {}
    oofs: dict[str, pd.DataFrame] = {}
    for name, model in models.items():
        model.fit(train, ytr)
        preds[name] = model.predict_proba(test)
        oofs[name] = model.oof_
        print(f"fitted {name}", flush=True)
    stack_pred = stack_ensemble({k: oofs[k] for k in ("random_forest", "lightgbm", "catboost", "xgboost_independent")},
                                {k: preds[k] for k in ("random_forest", "lightgbm", "catboost", "xgboost_independent")}, ytr)[1]
    preds["stacking_ensemble"] = stack_pred

    y = yte.to_numpy()
    rng = np.random.default_rng(SEED)
    draws = [rng.integers(0, len(y), len(y)) for _ in range(args.boot)]

    def macro(name: str, idx: np.ndarray) -> float:
        p = preds[name][list(TARGETS)].to_numpy()
        return float(np.mean([roc_auc_score(y[idx, j], p[idx, j]) for j in range(len(TARGETS))]))

    everyone = np.arange(len(y))
    cascade_boot = np.array([macro("xgboost_cascade", d) for d in draws])
    rows: dict[str, object] = {}
    for name, label in NAMES.items():
        other_boot = np.array([macro(name, d) for d in draws])
        diff = cascade_boot - other_boot
        rows[name] = {
            "label": label, "macro_auroc": macro(name, everyone),
            "difference_cascade_minus_this": macro("xgboost_cascade", everyone) - macro(name, everyone),
            "difference_ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
            "share_of_resamples_cascade_not_better": float((diff <= 0).mean()),
        }
        print(f"{label:28s} cascade - this = {rows[name]['difference_cascade_minus_this']:+.4f} "  # type: ignore[index]
              f"95% CI {rows[name]['difference_ci95']}", flush=True)  # type: ignore[index]
    out.write_text(json.dumps({"mode": "strict", "test_cycle": TEST_CYCLE, "n_test": len(y), "resamples": args.boot,
                               "cascade_macro_auroc": macro("xgboost_cascade", everyone), "comparators": rows}, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
