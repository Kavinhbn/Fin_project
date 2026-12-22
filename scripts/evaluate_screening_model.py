r"""Is a model trained only on adults who do not know they are ill better at finding them? (protocol: paper/PROTOCOL_SCREENING_MODEL.md)

Cycles D-I only, leave-one-cycle-out. A = the shipped strict cascade fitted on every adult of the other cycles; B = one XGBoost per disease,
same parameters and inputs, fitted only on adults of the other cycles who do not already know they have that disease.
Run from the repository root:  .venv\Scripts\python scripts\evaluate_screening_model.py
Refuses to overwrite --out. A --quick run only tests the code; its numbers are not reportable.
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401  (repo root on sys.path)
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import roc_auc_score

from common.config import SEED, set_global_seed
from data_preprocessing.features import select_features
from data_preprocessing.nhanes import build_dataset
from models.cascade import CascadeModel, xgb_factory
from models.train import split

ROOT = Path(__file__).resolve().parents[1]
TRAIN_CYCLES = ["D", "E", "F", "G", "H", "I"]
DISEASES = ("diabetes", "hypertension")
MIN_GAIN, MIN_CYCLES_NOT_WORSE = 0.010, 5
FLAG_SHARES = (0.10, 0.20)


def knows(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Adults who already know they have the disease (same definition as scripts/analyze_new_inputs.py::told_by_doctor)."""
    return {"diabetes": (df["DIQ010"] == 1) | (df["DIQ050"] == 1) | (df["DIQ070"] == 1),
            "hypertension": (df["BPQ020"] == 1) | (df["BPQ040A"] == 1)}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fit_screening_model(train: pd.DataFrame, disease: str, params: dict) -> Any:
    """B: XGBoost on the adults who do not know they have `disease`, strict inputs of that head, label = measured disease."""
    keep = ~knows(train)[disease].to_numpy()
    cols = [c for c in select_features(disease, "strict") if c in train.columns]
    est = xgb_factory(params)()
    est.fit(train.loc[keep, cols], train.loc[keep, disease].astype(int))
    return est, cols


def share_found(y: np.ndarray, p: np.ndarray, share: float) -> float:
    k = max(1, round(share * len(y)))
    top = np.argsort(-p, kind="stable")[:k]
    return float(y[top].sum() / y.sum())


def boot_diff(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return np.array([roc_auc_score(y[i], pb[i]) - roc_auc_score(y[i], pa[i]) for i in idx])


def run_final(args: argparse.Namespace, params: dict, started: datetime, out_path: Path) -> None:
    """Stage 2: B fitted on every adult of cycles D-I who does not know they are ill; A = the committed strict model; scored on cycle J once."""
    import joblib

    train, test = split(build_dataset(ROOT / "data" / "raw"))
    if args.quick:
        train, test = train.sample(6000, random_state=SEED).reset_index(drop=True), test.sample(1500, random_state=SEED).reset_index(drop=True)
    n_boot = 50 if args.quick else args.boot
    pa_all = joblib.load(ROOT / "models" / "artifacts" / "strict" / "bundle.joblib")["model"].predict_proba(test)
    rng = np.random.RandomState(SEED)
    known, res = knows(test), {}
    for d in DISEASES:
        est, cols = fit_screening_model(train, d, params)
        group = (~known[d]).to_numpy()
        y = test.loc[group, d].astype(int).to_numpy()
        pa, pb = pa_all.loc[group, d].to_numpy(), est.predict_proba(test.loc[group, cols])[:, 1]
        idx = rng.randint(0, len(y), size=(n_boot, len(y)))
        diffs = boot_diff(y, pa, pb, idx)
        diff = float(roc_auc_score(y, pb) - roc_auc_score(y, pa))
        ci = [float(v) for v in np.percentile(diffs, [2.5, 97.5])]
        res[d] = {"n_adults_who_do_not_know": int(group.sum()), "undiagnosed_cases": int(y.sum()),
                  "auroc_A_committed_model": float(roc_auc_score(y, pa)), "auroc_B_screening_model": float(roc_auc_score(y, pb)),
                  "difference_B_minus_A": diff, "difference_ci95": ci,
                  "share_of_undiagnosed_found": {f"top {int(100 * s)}%": {"A": share_found(y, pa, s), "B": share_found(y, pb, s)}
                                                 for s in FLAG_SHARES},
                  "statement": {"interval_above_zero": bool(ci[0] > 0), f"difference_at_least_{MIN_GAIN}": bool(diff >= MIN_GAIN),
                                "B_is_better": bool(ci[0] > 0 and diff >= MIN_GAIN)}}
        print(f"\n{d} (cycle J): {int(y.sum())} undiagnosed cases among {int(group.sum()):,} adults who do not know")
        print(f"  AUROC  A {res[d]['auroc_A_committed_model']:.3f}   B {res[d]['auroc_B_screening_model']:.3f}   B-A {diff:+.4f} "
              f"(95% CI {ci[0]:+.4f} to {ci[1]:+.4f});  statement: {res[d]['statement']['B_is_better']}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "run_at": started.isoformat(timespec="seconds"), "quick_mode": args.quick, "stage": "final (cycle J, once)",
        "bootstrap_resamples": n_boot, "n_train": len(train), "n_test": len(test), "protocol": "paper/PROTOCOL_SCREENING_MODEL.md",
        "environment": f"python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, "
                       f"scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}",
        "results": res}, indent=1), encoding="utf-8")
    log(f"written {out_path}" + ("  (QUICK: not reportable)" if args.quick else ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--quick", action="store_true", help="small run to test the code; numbers are not for reporting")
    ap.add_argument("--final", action="store_true", help="Stage 2: fit B on cycles D-I and score cycle J once (A = the committed strict model)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    started = datetime.now(timezone.utc)
    stem = "screening_model_J" if args.final else "screening_model"
    out_path = args.out or ROOT / "reports" / f"{stem}_{started:%Y%m%d_%H%M%S}.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists; refusing to overwrite (pass a new --out)")
    if not (ROOT / "paper" / "PROTOCOL_SCREENING_MODEL.md").exists():
        raise SystemExit("paper/PROTOCOL_SCREENING_MODEL.md is missing: the protocol must exist before scoring")
    logging.disable(logging.WARNING)
    set_global_seed()
    params = {k: v for k, v in json.loads((ROOT / "reports" / "best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    df = build_dataset(ROOT / "data" / "raw")
    df = df[df["CYCLE"].isin(TRAIN_CYCLES)].reset_index(drop=True)
    if args.quick:
        df = df.sample(6000, random_state=SEED).reset_index(drop=True)
    n_boot = 50 if args.quick else args.boot
    log(f"{len(df):,} adults, cycles {TRAIN_CYCLES}, {n_boot} bootstrap resamples")

    if args.final:
        run_final(args, params, started, out_path)
        return

    PA = pd.DataFrame(np.nan, index=df.index, columns=list(DISEASES))
    PB = PA.copy()
    for held in TRAIN_CYCLES:
        t0 = time.time()
        fit, val = df[df["CYCLE"] != held], df[df["CYCLE"] == held]
        if len(val) == 0:
            continue
        A = CascadeModel(xgb_factory(params), "strict").fit(fit, fit[["diabetes", "hypertension", "cvd"]].astype(int))
        pa = A.predict_proba(val)
        for d in DISEASES:
            PA.loc[val.index, d] = pa[d].to_numpy()
            est, cols = fit_screening_model(fit, d, params)
            PB.loc[val.index, d] = est.predict_proba(val[cols])[:, 1]
        log(f"  held-out cycle {held} done in {time.time() - t0:.0f}s")

    rng = np.random.RandomState(SEED)
    res: dict[str, Any] = {}
    known = knows(df)
    for d in DISEASES:
        group = (~known[d]).to_numpy()                      # adults who do not know they have it: non-cases and undiagnosed cases
        y = df.loc[group, d].astype(int).to_numpy()
        pa, pb = PA.loc[group, d].to_numpy(), PB.loc[group, d].to_numpy()
        idx = rng.randint(0, len(y), size=(n_boot, len(y)))
        diffs = boot_diff(y, pa, pb, idx)
        per_cycle = {}
        for c in TRAIN_CYCLES:
            m = (df.loc[group, "CYCLE"] == c).to_numpy()
            if m.sum() and 0 < y[m].sum() < m.sum():
                per_cycle[c] = {"n": int(m.sum()), "undiagnosed_cases": int(y[m].sum()), "auroc_A": float(roc_auc_score(y[m], pa[m])),
                                "auroc_B": float(roc_auc_score(y[m], pb[m])),
                                "difference": float(roc_auc_score(y[m], pb[m]) - roc_auc_score(y[m], pa[m]))}
        diff = float(roc_auc_score(y, pb) - roc_auc_score(y, pa))
        ci = [float(v) for v in np.percentile(diffs, [2.5, 97.5])]
        not_worse = sum(v["difference"] >= 0 for v in per_cycle.values())
        res[d] = {
            "n_adults_who_do_not_know": int(group.sum()), "undiagnosed_cases": int(y.sum()), "prevalence_among_them": float(y.mean()),
            "auroc_A_shipped_design": float(roc_auc_score(y, pa)), "auroc_B_screening_model": float(roc_auc_score(y, pb)),
            "difference_B_minus_A": diff, "difference_ci95": ci,
            "share_of_undiagnosed_found": {f"top {int(100 * s)}%": {"A": share_found(y, pa, s), "B": share_found(y, pb, s)}
                                           for s in FLAG_SHARES},
            "per_cycle": per_cycle, "cycles_B_not_worse": int(not_worse),
            "statement": {"interval_above_zero": bool(ci[0] > 0), f"difference_at_least_{MIN_GAIN}": bool(diff >= MIN_GAIN),
                          f"not_worse_in_{MIN_CYCLES_NOT_WORSE}_of_6_cycles": bool(not_worse >= MIN_CYCLES_NOT_WORSE),
                          "B_is_better": bool(ci[0] > 0 and diff >= MIN_GAIN and not_worse >= MIN_CYCLES_NOT_WORSE)},
        }
        r = res[d]
        print(f"\n{d}: {r['undiagnosed_cases']:,} undiagnosed cases among {r['n_adults_who_do_not_know']:,} adults who do not know")
        print(f"  AUROC  A {r['auroc_A_shipped_design']:.3f}   B {r['auroc_B_screening_model']:.3f}   B-A {diff:+.4f} "
              f"(95% CI {ci[0]:+.4f} to {ci[1]:+.4f});  B not worse in {not_worse}/6 cycles")
        for k, v in r["share_of_undiagnosed_found"].items():
            print(f"  {k} flagged finds  A {v['A']:.1%}   B {v['B']:.1%}")
        print(f"  statement: {r['statement']['B_is_better']}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "run_at": started.isoformat(timespec="seconds"), "quick_mode": args.quick, "bootstrap_resamples": n_boot, "n": len(df),
        "protocol": "paper/PROTOCOL_SCREENING_MODEL.md",
        "environment": f"python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, "
                       f"scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}",
        "results": res}, indent=1), encoding="utf-8")
    log(f"written {out_path}" + ("  (QUICK: not reportable)" if args.quick else ""))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
