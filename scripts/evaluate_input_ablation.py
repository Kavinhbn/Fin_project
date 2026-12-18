r"""Which added inputs raise held-out accuracy? One group at a time, strict mode, cycle J as the test set.

Every arm is the same independent-XGBoost model with the same hyper-parameters (reports/best_params.json);
only the list of inputs changes, so a difference is due to the inputs and nothing else. Strict mode still
withholds glucose/HbA1c from the diabetes model and blood pressure from the hypertension model.

Usage: .venv\Scripts\python scripts\evaluate_input_ablation.py [--out reports/input_ablation.json] [--boot 500]
Refuses to overwrite an existing --out.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import _bootstrap  # noqa: F401  (repo root on sys.path)
import numpy as np
from sklearn.metrics import roc_auc_score

from common.config import TARGETS, set_global_seed
from data_preprocessing import features
from data_preprocessing.features import CORE_FEATURES, select_features
from data_preprocessing.nhanes import TEST_CYCLE, build_dataset
from models.cascade import IndependentModel, xgb_factory
from models.evaluate import choose_thresholds, full_report

GROUPS: dict[str, list[str]] = {
    "Family history (heart attack, diabetes)": ["FAM_HEART_ATTACK", "FAM_DIABETES"],
    "Pulse rate": ["BPXPLS"],
    "Blood chemistry (creatinine, uric acid, ALT, AST, GGT, albumin, BUN)":
        ["LBXSCR", "LBXSUA", "LBXSATSI", "LBXSASSI", "LBXSGTSI", "LBXSAL", "LBXSBU"],
    "Blood count (WBC, haemoglobin, platelets, RDW)": ["LBXWBCSI", "LBXHGB", "LBXPLTSI", "LBXRDW"],
    "Urine albumin/creatinine ratio": ["ACR"],
}


def evaluate(cols: list[str], train, test, params: dict[str, float], boot: int) -> dict[str, object]:
    features.BASE_FEATURES[:] = cols  # select_features() reads its input list from here
    ytr, yte = train[list(TARGETS)].astype(int), test[list(TARGETS)].astype(int)
    model = IndependentModel(xgb_factory(params), "strict").fit(train[train.columns], ytr)
    pred = model.predict_proba(test[train.columns])
    report = full_report(yte, pred, choose_thresholds(ytr, model.oof_), boot)
    low, high = report["bootstrap"]["macro_auroc"]["ci"]  # type: ignore[index]
    return {
        # inputs the CVD head sees: the listed ones plus glucose, HbA1c and blood pressure, which strict mode
        # withholds only from the head whose label they define
        "n_inputs": len(select_features("cvd", "strict")),
        "macro_auroc": float(np.mean([roc_auc_score(yte[t], pred[t]) for t in TARGETS])),
        "macro_auroc_ci": [low, high],
        "per_disease": {t: float(roc_auc_score(yte[t], pred[t])) for t in TARGETS},
        "macro_f1": report["multilabel"]["macro_f1"],  # type: ignore[index]
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="reports/input_ablation.json")
    parser.add_argument("--boot", type=int, default=500)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists; refusing to overwrite (pass a new --out)")
    logging.disable(logging.WARNING)
    set_global_seed()
    df = build_dataset()
    train = df[df["CYCLE"] != TEST_CYCLE].reset_index(drop=True)
    test = df[df["CYCLE"] == TEST_CYCLE].reset_index(drop=True)
    params = {k: v for k, v in json.loads(Path("reports/best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    base = list(CORE_FEATURES)
    arms = {"Original inputs": base}
    arms.update({f"+ {name}": base + cols for name, cols in GROUPS.items()})
    arms["All inputs (original + every group above)"] = base + [c for cols in GROUPS.values() for c in cols]
    results = {}
    for name, cols in arms.items():
        results[name] = evaluate(cols, train, test, params, args.boot)
        print(f"{name[:70]:72s} macro AUROC {results[name]['macro_auroc']:.4f}", flush=True)
    out.write_text(json.dumps({
        "test_cycle": TEST_CYCLE, "n_train": len(train), "n_test": len(test), "mode": "strict",
        "model": "independent XGBoost heads, reports/best_params.json (identical for every arm)",
        "bootstrap_resamples": args.boot, "arms": results,
    }, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
