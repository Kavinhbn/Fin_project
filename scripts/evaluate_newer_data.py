r"""Test the pre-set rules of paper/PROTOCOL_NEWER_DATA.md: does learning from every US NHANES year beat the shipped model on 2021-23?

Cycle L (2021-23) is split in two halves by survey cluster; each half is scored by models that never saw it:
  A       the committed strict bundle (trained on 2005-2016)
  B       cascade on A-C + D-I + J (or P with --p-dir) + the other half of L
  B-noAC  B without 1999-2004 (decides only whether the older years stay)
Same hyper-parameters (reports/best_params.json), strict inputs. Refuses to overwrite --out. --quick numbers are not reportable.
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

euc = eec.euc
ROOT = eec.ROOT
import joblib
import numpy as np
import pandas as pd
import xgboost
from sklearn.metrics import roc_auc_score

from common.config import SEED, TARGETS, set_global_seed
from data_preprocessing.features import select_features
from models.cascade import CascadeModel, xgb_factory
from models.conformal import ConformalSets, covariate_shift_weights
from models.evaluate import expected_calibration_error

SPLIT_SEED = 42
ALPHA = 0.1


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cluster_halves(L: pd.DataFrame) -> np.ndarray:
    """0/1 half for every L adult; whole survey clusters (stratum x PSU) stay together."""
    keys = L["SDMVSTRA"].astype(int).astype(str) + "_" + L["SDMVPSU"].astype(int).astype(str)
    clusters = np.array(sorted(keys.unique()))
    np.random.RandomState(SPLIT_SEED).shuffle(clusters)
    first = set(clusters[: len(clusters) // 2])
    return np.where(keys.isin(first), 0, 1)


def used_columns(df: pd.DataFrame) -> list[str]:
    return sorted({c for t in TARGETS for c in select_features(t, "strict")} & set(df.columns))


def fit_arm(train: pd.DataFrame, target_unlabeled: pd.DataFrame, params: dict) -> tuple[CascadeModel, ConformalSets]:
    Y = train[list(TARGETS)].astype(int)
    model = CascadeModel(xgb_factory(params), "strict").fit(train, Y)
    cols = used_columns(train)
    w, nw = covariate_shift_weights(train[cols], target_unlabeled[cols])
    return model, ConformalSets(ALPHA).fit(model.oof_, Y, w, nw)


def summary(Y: pd.DataFrame, P: pd.DataFrame, cover: dict[str, float]) -> dict:
    auc = {d: float(roc_auc_score(Y[d], P[d])) for d in TARGETS}
    return {"auroc": auc, "macro_auroc": float(np.mean(list(auc.values()))),
            "ece": {d: float(expected_calibration_error(Y[d].to_numpy(), P[d].to_numpy())) for d in TARGETS},
            "coverage": cover}


def paired(Y: pd.DataFrame, P1: pd.DataFrame, P0: pd.DataFrame, boots: np.ndarray) -> dict:
    def macro(P: pd.DataFrame, i: np.ndarray) -> float:
        return float(np.mean([roc_auc_score(Y[d].to_numpy()[i], P[d].to_numpy()[i]) for d in TARGETS]))
    diffs = np.array([macro(P1, i) - macro(P0, i) for i in boots])
    full = np.arange(len(Y))
    return {"difference": macro(P1, full) - macro(P0, full), "ci95": [float(v) for v in np.percentile(diffs, [2.5, 97.5])]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--p-dir", type=Path, default=None, help="folder with the 2017-March 2020 P_*.xpt files; P then replaces J")
    ap.add_argument("--quick", action="store_true", help="small run to test the code; numbers are not for reporting")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    started = datetime.now(timezone.utc)
    out = args.out or ROOT / "reports" / f"newer_data_{started:%Y%m%d_%H%M%S}.json"
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    if args.p_dir is not None:
        raise SystemExit("the P loader is not written yet: run without --p-dir, or add the loader first")
    set_global_seed()
    params = {k: v for k, v in json.loads((ROOT / "reports" / "best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    ref = euc.build_reference_dataset()                         # D-J, J lab panel on the earlier analyzer scale
    early = eec.build_early_dataset()                           # A-C
    L = euc.build_l_dataset(euc.RAW_L).reset_index(drop=True)   # 2021-23, bridged lab scale
    if args.quick:
        ref, early, L = (ref.sample(6000, random_state=SEED), early.sample(2000, random_state=SEED),
                         L.sample(2500, random_state=SEED).reset_index(drop=True))
    half = cluster_halves(L)
    log(f"D-J {len(ref):,} | A-C {len(early):,} | L {len(L):,} (halves {int((half == 0).sum()):,} / {int((half == 1).sum()):,})")
    shipped = joblib.load(ROOT / "models" / "artifacts" / "strict" / "bundle.joblib")
    YL = L[list(TARGETS)].astype(int)
    PA = shipped["model"].predict_proba(L).reset_index(drop=True)
    covA = {d: float(v) for d, v in shipped["conformal"].evaluate(PA, YL)["coverage_per_label"].items()}
    PB, PN = pd.DataFrame(index=L.index, columns=list(TARGETS), dtype=float), pd.DataFrame(index=L.index, columns=list(TARGETS), dtype=float)
    hitB = {d: np.zeros(len(L), bool) for d in TARGETS}
    uncB = {d: np.zeros(len(L), bool) for d in TARGETS}
    for h in (0, 1):
        test, other = L[half == h], L[half != h]
        base = pd.concat([ref, other], ignore_index=True)                  # D-J + other half of L
        for name, train, store in (("B", pd.concat([early, base], ignore_index=True), PB), ("B-noAC", base, PN)):
            log(f"half {h}: fitting {name} on {len(train):,} adults")
            model, conf = fit_arm(train, other, params)
            P = model.predict_proba(test)
            store.loc[test.index, :] = P.to_numpy()
            if name == "B":
                sets = conf.sets(P)
                for d in TARGETS:
                    y = test[d].astype(int).to_numpy()
                    s = np.asarray(sets[d])
                    hitB[d][test.index] = s[np.arange(len(y)), y]
                    uncB[d][test.index] = s.all(axis=1)
    covB = {d: float(hitB[d].mean()) for d in TARGETS}
    rng = np.random.RandomState(SEED)
    boots = rng.randint(0, len(L), size=(30 if args.quick else args.boot, len(L)))
    uncA = {d: float(v) for d, v in shipped["conformal"].evaluate(PA, YL)["uncertain_rate"].items()}
    res = {"uncertain_share": {"A": uncA, "B": {d: float(uncB[d].mean()) for d in TARGETS}},
           "A_shipped": summary(YL, PA, covA), "B_every_year": summary(YL, PB, covB), "B_noAC": summary(YL, PN, {}),
           "B_minus_A": paired(YL, PB, PA, boots), "BnoAC_minus_B": paired(YL, PN, PB, boots)}
    a, b = res["A_shipped"], res["B_every_year"]
    rules = {
        "1_macro_interval_above_zero": res["B_minus_A"]["ci95"][0] > 0,
        "2_no_disease_down_more_than_0.005": all(b["auroc"][d] - a["auroc"][d] >= -0.005 for d in TARGETS),
        "3_ece_not_worse_by_0.01": all(b["ece"][d] - a["ece"][d] <= 0.01 for d in TARGETS),
        "4_coverage_at_least_0.88_and_within_0.02": all(b["coverage"][d] >= 0.88 and b["coverage"][d] >= a["coverage"][d] - 0.02
                                                        for d in TARGETS),
    }
    res["rules"] = rules
    res["adopt_B"] = all(rules.values())
    res["keep_older_years"] = not (res["BnoAC_minus_B"]["ci95"][0] > 0)
    for k in ("A_shipped", "B_every_year", "B_noAC"):
        log(f"{k:13s} macro {res[k]['macro_auroc']:.4f}  " + "  ".join(f"{d} {res[k]['auroc'][d]:.3f}" for d in TARGETS))
    log(f"B-A {res['B_minus_A']['difference']:+.4f} CI {res['B_minus_A']['ci95']} | BnoAC-B {res['BnoAC_minus_B']['difference']:+.4f} "
        f"CI {res['BnoAC_minus_B']['ci95']}")
    log(f"ECE A {a['ece']}  B {b['ece']}")
    log(f"coverage A {covA}  B {covB}")
    log(f"rules {rules} -> adopt B: {res['adopt_B']}, keep 1999-2004: {res['keep_older_years']}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"run_at": started.isoformat(timespec="seconds"), "quick_mode": args.quick, "protocol": "paper/PROTOCOL_NEWER_DATA.md",
                               "split_seed": SPLIT_SEED, "n": {"D_J": len(ref), "A_C": len(early), "L": len(L)},
                               "environment": f"python {platform.python_version()}, xgboost {xgboost.__version__}", "results": res},
                              indent=1), encoding="utf-8")
    log(f"written {out}" + ("  (QUICK: not reportable)" if args.quick else ""))


if __name__ == "__main__":
    main()
