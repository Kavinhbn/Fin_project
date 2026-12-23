r"""Pregnancy sensitivity analysis (paper/PROTOCOL_PREGNANCY_SENSITIVITY.md): shipped strict cascade vs the same cascade refitted without
pregnant women, both scored on non-pregnant 2017-18 adults. Changes no model. Refuses to overwrite --out.
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
from datetime import datetime, timezone
from pathlib import Path

import _bootstrap  # noqa: F401  (repo root on sys.path)
import joblib
import numpy as np
import pandas as pd
import xgboost
from sklearn.metrics import roc_auc_score

from common.config import SEED, TARGETS, set_global_seed
from data_preprocessing.nhanes import CYCLES, build_dataset
from models.cascade import CascadeModel, xgb_factory
from models.evaluate import expected_calibration_error

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def pregnancy_flags() -> pd.DataFrame:
    frames = [pd.read_sas(RAW / f"DEMO_{c}.xpt", format="xport")[["SEQN", "RIDEXPRG"]].assign(CYCLE=c) for c in CYCLES]
    return pd.concat(frames, ignore_index=True)


def scores(Y: pd.DataFrame, P: pd.DataFrame) -> dict:
    auc = {d: float(roc_auc_score(Y[d], P[d])) for d in TARGETS}
    return {"auroc": auc, "macro_auroc": float(np.mean(list(auc.values()))),
            "ece": {d: float(expected_calibration_error(Y[d].to_numpy(), P[d].to_numpy())) for d in TARGETS}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    started = datetime.now(timezone.utc)
    out = args.out or ROOT / "reports" / f"pregnancy_sensitivity_{started:%Y%m%d_%H%M%S}.json"
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    logging.disable(logging.WARNING)
    set_global_seed()
    params = {k: v for k, v in json.loads((ROOT / "reports" / "best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    df = build_dataset(RAW).merge(pregnancy_flags(), on=["SEQN", "CYCLE"], how="left")
    preg = df["RIDEXPRG"].eq(1)
    train, test = df[df["CYCLE"] != "J"], df[df["CYCLE"] == "J"]
    counts = {"pregnant_train": int(preg[train.index].sum()), "pregnant_test": int(preg[test.index].sum()),
              "undetermined_code3_train": int(train["RIDEXPRG"].eq(3).sum()), "undetermined_code3_test": int(test["RIDEXPRG"].eq(3).sum()),
              "pregnant_by_cycle": {c: int((preg & df["CYCLE"].eq(c)).sum()) for c in CYCLES}}
    print("counts:", counts, flush=True)
    shipped = joblib.load(ROOT / "models" / "artifacts" / "strict" / "bundle.joblib")["model"]
    keep_tr = train[~preg[train.index]].reset_index(drop=True)
    B = CascadeModel(xgb_factory(params), "strict").fit(keep_tr, keep_tr[list(TARGETS)].astype(int))
    t_np = test[~preg[test.index]].reset_index(drop=True)
    Y = t_np[list(TARGETS)].astype(int)
    PA, PB = shipped.predict_proba(t_np).reset_index(drop=True), B.predict_proba(t_np).reset_index(drop=True)
    rng = np.random.RandomState(SEED)
    idx = rng.randint(0, len(Y), size=(args.boot, len(Y)))
    def macro(P: pd.DataFrame, i: np.ndarray) -> float:
        return float(np.mean([roc_auc_score(Y[d].to_numpy()[i], P[d].to_numpy()[i]) for d in TARGETS]))
    diffs = np.array([macro(PB, i) - macro(PA, i) for i in idx])
    diff = macro(PB, np.arange(len(Y))) - macro(PA, np.arange(len(Y)))
    ci = [float(v) for v in np.percentile(diffs, [2.5, 97.5])]
    t_p = test[preg[test.index]].reset_index(drop=True)
    preg_res = {"n": len(t_p), "cases": {d: int(t_p[d].sum()) for d in TARGETS},
                "shipped_auroc": {d: (float(roc_auc_score(t_p[d], shipped.predict_proba(t_p)[d])) if 0 < t_p[d].sum() < len(t_p) else None)
                                  for d in TARGETS}}
    res = {"counts": counts, "test_rows_non_pregnant": len(t_np), "A_shipped": scores(Y, PA), "B_excluded": scores(Y, PB),
           "B_minus_A": {"difference": diff, "ci95": ci}, "pregnant_test_women_shipped_model": preg_res,
           "no_material_effect": bool((ci[0] <= 0 <= ci[1]) or abs(diff) < 0.005)}
    print(f"A {res['A_shipped']['macro_auroc']:.4f}  B {res['B_excluded']['macro_auroc']:.4f}  B-A {diff:+.4f} CI {ci}", flush=True)
    print(f"ECE A {res['A_shipped']['ece']}  B {res['B_excluded']['ece']}", flush=True)
    print(f"pregnant 2017-18 women: {preg_res}", flush=True)
    print(f"no material effect: {res['no_material_effect']}", flush=True)
    out.write_text(json.dumps({"run_at": started.isoformat(timespec="seconds"), "protocol": "paper/PROTOCOL_PREGNANCY_SENSITIVITY.md",
                               "environment": f"python {platform.python_version()}, xgboost {xgboost.__version__}", "results": res},
                              indent=1), encoding="utf-8")
    print(f"written {out}")


if __name__ == "__main__":
    main()
