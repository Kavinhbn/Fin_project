r"""Would more training data, newer data, or older data help? A diagnostic on cycle J (2017-18, a comparison set, not untouched).

Three questions, all with the shipped hyper-parameters (reports/best_params.json), strict inputs, one XGBoost per disease
(the cascade scores the same as independent XGBoost on J, so the cheaper model answers the data question):
  1. learning curve: random 10/25/50/75/100% of the 2005-2016 adults (3 seeds below 100%);
  2. recency: train on the newest k cycles only (I; H-I; ... ; D-I);
  3. older years: D-I plus NHANES 1999-2004 (cycles A-C).
Reported: macro AUROC on J and the paired bootstrap difference against the full D-I model. Nothing here changes a model; it informs
paper/PROTOCOL_NEWER_DATA.md. Refuses to overwrite --out.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_earlier_cycles as eec

ROOT = eec.ROOT
import numpy as np
import pandas as pd
import xgboost
from sklearn.metrics import roc_auc_score

from common.config import SEED, TARGETS, set_global_seed
from data_preprocessing.features import select_features
from models.cascade import xgb_factory

FRACTIONS = (0.10, 0.25, 0.50, 0.75)
SEEDS = (0, 1, 2)
WINDOWS = ("I", "HI", "GHI", "FGHI", "EFGHI", "DEFGHI")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, params: dict) -> pd.DataFrame:
    out = {}
    for d in TARGETS:
        cols = [c for c in select_features(d, "strict") if c in train.columns]
        est = xgb_factory(params)().fit(train[cols], train[d].astype(int))
        out[d] = est.predict_proba(test[cols])[:, 1]
    return pd.DataFrame(out)


def macro(Y: pd.DataFrame, P: pd.DataFrame, idx: np.ndarray | None = None) -> float:
    if idx is None:
        return float(np.mean([roc_auc_score(Y[d], P[d]) for d in TARGETS]))
    return float(np.mean([roc_auc_score(Y[d].to_numpy()[idx], P[d].to_numpy()[idx]) for d in TARGETS]))


def compare(Y: pd.DataFrame, P: pd.DataFrame, ref: pd.DataFrame, boots: np.ndarray) -> dict:
    diffs = np.array([macro(Y, P, i) - macro(Y, ref, i) for i in boots])
    return {"macro_auroc": macro(Y, P), "per_disease": {d: float(roc_auc_score(Y[d], P[d])) for d in TARGETS},
            "minus_full_D_I": macro(Y, P) - macro(Y, ref), "ci95": [float(v) for v in np.percentile(diffs, [2.5, 97.5])]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--quick", action="store_true", help="small run to test the code; numbers are not for reporting")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    started = datetime.now(timezone.utc)
    out = args.out or ROOT / "reports" / f"data_curve_{started:%Y%m%d_%H%M%S}.json"
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    set_global_seed()
    params = {k: v for k, v in json.loads((ROOT / "reports" / "best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    df = eec.euc.build_reference_dataset()
    train, test = df[df["CYCLE"] != "J"].reset_index(drop=True), df[df["CYCLE"] == "J"].reset_index(drop=True)
    early = eec.build_early_dataset()
    if args.quick:
        train, test, early = (train.sample(5000, random_state=SEED), test.sample(1500, random_state=SEED).reset_index(drop=True),
                              early.sample(2000, random_state=SEED))
    Y = test[list(TARGETS)].astype(int).reset_index(drop=True)
    rng = np.random.RandomState(SEED)
    n_boot = 30 if args.quick else args.boot
    boots = rng.randint(0, len(Y), size=(n_boot, len(Y)))
    log(f"train D-I {len(train):,} adults, A-C {len(early):,}, test J {len(test):,}")
    ref = fit_predict(train, test, params)
    res: dict = {"full_D_I": {"n_train": len(train), "macro_auroc": macro(Y, ref),
                              "per_disease": {d: float(roc_auc_score(Y[d], ref[d])) for d in TARGETS}}}
    log(f"full D-I: {res['full_D_I']['macro_auroc']:.4f}")
    res["learning_curve"] = {}
    for f in FRACTIONS:
        runs = []
        for s in SEEDS:
            sub = train.sample(frac=f, random_state=SEED + s)
            runs.append({"seed": s, "n_train": len(sub), **compare(Y, fit_predict(sub, test, params), ref, boots)})
        res["learning_curve"][str(f)] = {"mean_macro_auroc": float(np.mean([r["macro_auroc"] for r in runs])), "runs": runs}
        log(f"  {int(f * 100)}% of D-I: mean {res['learning_curve'][str(f)]['mean_macro_auroc']:.4f}")
    res["recency"] = {}
    for w in WINDOWS:
        sub = train[train["CYCLE"].isin(list(w))]
        res["recency"][w] = {"n_train": len(sub), **compare(Y, fit_predict(sub, test, params), ref, boots)}
        log(f"  cycles {w}: {res['recency'][w]['macro_auroc']:.4f} (n={len(sub):,}) diff {res['recency'][w]['minus_full_D_I']:+.4f}")
    both = pd.concat([early, train], ignore_index=True)
    res["older_years_A_C_plus_D_I"] = {"n_train": len(both), **compare(Y, fit_predict(both, test, params), ref, boots)}
    log(f"  A-C + D-I: {res['older_years_A_C_plus_D_I']['macro_auroc']:.4f} diff {res['older_years_A_C_plus_D_I']['minus_full_D_I']:+.4f} "
        f"CI {res['older_years_A_C_plus_D_I']['ci95']}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"run_at": started.isoformat(timespec="seconds"), "quick_mode": args.quick, "bootstrap_resamples": n_boot,
                               "test": "cycle J (comparison set)", "model": "independent XGBoost per disease, strict inputs, shipped params",
                               "environment": f"python {platform.python_version()}, xgboost {xgboost.__version__}", "results": res},
                              indent=1), encoding="utf-8")
    log(f"written {out}" + ("  (QUICK: not reportable)" if args.quick else ""))


if __name__ == "__main__":
    main()
