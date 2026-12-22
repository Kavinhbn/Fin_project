r"""What does the SHIPPED strict model do when inputs are left blank? (protocol: paper/PROTOCOL_MISSING_INPUTS.md)

Inputs are set to missing at prediction time only, in eight nested scenarios, for the 5,525 adults of cycle J. The model, its thresholds and its
conformal sets are the committed bundle, unchanged: nothing is refitted or recalibrated. Cycle J is a comparison set here; no decision about the
model rests on this analysis.

Per scenario: AUROC per disease and macro (95% percentile intervals, paired bootstrap, the same resamples for every scenario), the paired difference
from the full-input scenario, ECE, mean predicted risk against observed prevalence, conformal coverage and the share answered "uncertain".
Run from the repository root:  .venv\Scripts\python scripts\evaluate_missing_inputs.py
Refuses to overwrite --out. A --quick run is only a code test; its numbers are not reportable.
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import time
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401  (repo root on sys.path)
import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import roc_auc_score

from common.config import SEED, TARGETS, set_global_seed
from data_preprocessing.nhanes import build_dataset
from models.evaluate import expected_calibration_error
from models.train import split

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "models" / "artifacts" / "strict" / "bundle.joblib"

# Nested removal. Each step lists only the inputs it ADDS to the set that is missing.
STEPS: list[tuple[str, str, list[str]]] = [
    ("S0", "All inputs", []),
    ("S1", "no urine test", ["ACR"]),
    ("S2", "+ no blood count", ["LBXWBCSI", "LBXHGB", "LBXPLTSI", "LBXRDW"]),
    ("S3", "+ no blood chemistry", ["LBXSCR", "LBXSUA", "LBXSATSI", "LBXSASSI", "LBXSGTSI", "LBXSAL", "LBXSBU"]),
    ("S4", "+ no family history or pulse", ["FAM_HEART_ATTACK", "FAM_DIABETES", "BPXPLS"]),
    ("S5", "+ no glucose, HbA1c, cholesterol or triglycerides", ["LBXGH", "LBXGLU", "LBXTC", "LBDHDD", "LBDLDL", "LBXTR"]),
    ("S6", "+ no blood pressure", ["SBP_MEAN", "DBP_MEAN"]),
    ("S7", "age, sex and BMI only", ["SMOKER", "RIDRETH1", "EDUCATION", "INCOME_RATIO", "VIGOROUS_ACTIVITY"]),
]
ORDER_RISE = 0.002        # statement 2: macro AUROC may not rise by more than this from one scenario to the next
UNCERTAIN_FALL = 0.005    # statement 3: the uncertain share may not fall by more than this (0.5 points)


def reference_floor() -> float:
    """Macro AUROC of the age + sex + BMI regression on cycle J from the newest complete Colab comparison run."""
    for path in sorted((ROOT / "reports").glob("baselines_positioning_*.json"), reverse=True):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not data.get("quick_mode") and data["models"]["age_sex_bmi"].get("status") == "ok":
            return float(data["models"]["age_sex_bmi"]["macro_auroc"])
    raise FileNotFoundError("no complete reports/baselines_positioning_*.json with the age + sex + BMI model")


def mask(test: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    x = test.copy()
    for c in columns:
        if c in x.columns:
            x[c] = np.nan
    return x


def auroc_boot(y: np.ndarray, p: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return np.array([roc_auc_score(y[i], p[i]) for i in idx])


def run(test: pd.DataFrame, bundle: dict[str, Any], n_boot: int) -> dict[str, Any]:
    model, conformal = bundle["model"], bundle["conformal"]
    Y = test[list(TARGETS)].astype(int)
    rng = np.random.RandomState(SEED)
    idx = rng.randint(0, len(test), size=(n_boot, len(test)))      # the same resamples for every scenario
    missing: list[str] = []
    scenarios: list[dict[str, Any]] = []
    base_boot: np.ndarray | None = None
    for sid, name, added in STEPS:
        missing = missing + added
        P = model.predict_proba(mask(test, missing))
        cov = conformal.evaluate(P, Y)
        boots = {t: auroc_boot(Y[t].to_numpy(), P[t].to_numpy(), idx) for t in TARGETS}
        macro_boot = np.mean([boots[t] for t in TARGETS], axis=0)
        if base_boot is None:
            base_boot = macro_boot
        diff = macro_boot - base_boot
        per = {}
        for t in TARGETS:
            y, p = Y[t].to_numpy(), P[t].to_numpy()
            per[t] = {"auroc": float(roc_auc_score(y, p)), "auroc_ci95": [float(v) for v in np.percentile(boots[t], [2.5, 97.5])],
                      "ece": float(expected_calibration_error(y, p)), "mean_predicted": float(p.mean()), "observed": float(y.mean()),
                      "coverage": cov["coverage_per_label"][t], "uncertain_rate": cov["uncertain_rate"][t]}
        macro = float(np.mean([per[t]["auroc"] for t in TARGETS]))
        scenarios.append({"id": sid, "name": name, "n_inputs_missing": len(missing), "missing": list(missing), "per_label": per,
                          "macro_auroc": macro, "macro_auroc_ci95": [float(v) for v in np.percentile(macro_boot, [2.5, 97.5])],
                          "macro_minus_S0": {"difference": macro - scenarios[0]["macro_auroc"] if scenarios else 0.0,
                                             "ci95": [float(v) for v in np.percentile(diff, [2.5, 97.5])]},
                          "coverage_joint": cov["coverage_joint"]})
        print(f"  {sid} {name:55s} macro AUROC {macro:.3f}  uncertain "
              + " / ".join(f"{per[t]['uncertain_rate']:.2f}" for t in TARGETS) + "  coverage "
              + " / ".join(f"{per[t]['coverage']:.3f}" for t in TARGETS), flush=True)
    return {"scenarios": scenarios}


def statements(res: dict[str, Any], floor: float) -> dict[str, Any]:
    sc = res["scenarios"]
    below = [s["id"] for s in sc if s["macro_auroc"] < floor]
    rises = [(a["id"], b["id"], b["macro_auroc"] - a["macro_auroc"]) for a, b in pairwise(sc)
             if b["macro_auroc"] - a["macro_auroc"] > ORDER_RISE]
    falls = {t: [(a["id"], b["id"], a["per_label"][t]["uncertain_rate"] - b["per_label"][t]["uncertain_rate"])
                 for a, b in pairwise(sc)
                 if a["per_label"][t]["uncertain_rate"] - b["per_label"][t]["uncertain_rate"] > UNCERTAIN_FALL] for t in TARGETS}
    under = {s["id"]: [t for t in TARGETS if s["per_label"][t]["coverage"] < 1 - 0.1] for s in sc}
    return {
        "1_floor": {"age_sex_bmi_macro_auroc": floor, "scenarios_below_floor": below, "holds": not below},
        "2_order": {"allowed_rise": ORDER_RISE, "rises": [{"from": a, "to": b, "rise": r} for a, b, r in rises], "holds": not rises},
        "3_abstention_reacts": {"allowed_fall": UNCERTAIN_FALL,
                                "falls": {t: [{"from": a, "to": b, "fall": f} for a, b, f in v] for t, v in falls.items()},
                                "holds": not any(falls.values())},
        "4_coverage_reported_only": {"scenarios_with_coverage_below_0.90": {k: v for k, v in under.items() if v},
                                     "expectation_stated_before_scoring": "coverage falls below 0.90 in the heavier scenarios"},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--boot", type=int, default=1000)
    parser.add_argument("--quick", action="store_true", help="small run to test the code; numbers are not for reporting")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    started = datetime.now(timezone.utc)
    out_path = args.out or ROOT / "reports" / f"missing_inputs_{started:%Y%m%d_%H%M%S}.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists; refusing to overwrite (pass a new --out)")
    logging.disable(logging.WARNING)
    set_global_seed()
    if not (ROOT / "paper" / "PROTOCOL_MISSING_INPUTS.md").exists():
        raise SystemExit("paper/PROTOCOL_MISSING_INPUTS.md is missing: the protocol must exist before scoring")
    bundle = joblib.load(BUNDLE)
    _, test = split(build_dataset(ROOT / "data" / "raw"))
    if args.quick:
        test = test.sample(800, random_state=SEED).reset_index(drop=True)
    n_boot = 50 if args.quick else args.boot
    floor = reference_floor()
    print(f"cycle J adults: {len(test):,}; resamples {n_boot}; model {bundle['version']} (strict, unchanged)", flush=True)
    t0 = time.time()
    res = run(test, bundle, n_boot)
    res["statements"] = statements(res, floor)
    print("\nstatements: " + ", ".join(f"{k}: {v.get('holds', 'reported')}" for k, v in res["statements"].items())
          + f"  ({time.time() - t0:.0f}s)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "run_at": started.isoformat(timespec="seconds"), "quick_mode": args.quick, "bootstrap_resamples": n_boot, "n": len(test),
        "model_version": bundle["version"], "protocol": "paper/PROTOCOL_MISSING_INPUTS.md",
        "environment": f"python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, "
                       f"scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}",
        "results": res}, indent=1), encoding="utf-8")
    print(f"written {out_path}" + ("  (QUICK: not reportable)" if args.quick else ""))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
