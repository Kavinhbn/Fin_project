r"""Which input groups to keep, decided on the TRAINING cycles only (the test cycle is not touched).

Leave-one-cycle-out cross-validation over the training cycles D-I: for each cycle, train on the other five, score the held-out
one. Every candidate input set uses the same plain per-disease XGBoost classifiers (no calibration or out-of-fold step: AUROC does
not depend on them) and hyper-parameters (reports/best_params.json), so a difference comes from the inputs. Candidate groups are the ones in the paper plus three that were considered and are NOT in
the model (waist and height, smoking status, "ever told high cholesterol"); the last is a doctor-told answer from the same
questionnaire block as the hypertension label and is excluded on principle whatever its score.

Usage: .venv\Scripts\python scripts\evaluate_input_selection.py [--out reports/input_selection_cv.json]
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
from data_preprocessing import features, nhanes
from data_preprocessing.features import CORE_FEATURES
from models.cascade import xgb_factory

# Columns that exist in the already-downloaded files but are not part of the production pipeline.
CONSIDERED = {"BMX": ["BMXWAIST", "BMXHT"], "SMQ": ["SMQ040"], "BPQ": ["BPQ080"]}
GROUPS: dict[str, list[str]] = {
    "family history": ["FAM_HEART_ATTACK", "FAM_DIABETES"],
    "pulse": ["BPXPLS"],
    "blood chemistry": ["LBXSCR", "LBXSUA", "LBXSATSI", "LBXSASSI", "LBXSGTSI", "LBXSAL", "LBXSBU"],
    "blood count": ["LBXWBCSI", "LBXHGB", "LBXPLTSI", "LBXRDW"],
    "urine albumin/creatinine": ["ACR"],
}
NOT_ADOPTED: dict[str, list[str]] = {
    "waist and height": ["BMXWAIST", "BMXHT"],
    "smoking status": ["SMOKING_STATUS"],
    "ever told high cholesterol": ["TOLD_HIGH_CHOL"],
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="reports/input_selection_cv.json")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists; refusing to overwrite (pass a new --out)")
    logging.disable(logging.WARNING)
    set_global_seed()
    for comp, cols in CONSIDERED.items():
        have = nhanes.COMPONENTS.get(comp, ["SEQN"])
        nhanes.COMPONENTS[comp] = have + [c for c in cols if c not in have]
    df = nhanes.build_dataset()
    df["TOLD_HIGH_CHOL"] = df["BPQ080"].map({1: 1.0, 2: 0.0})
    df["SMOKING_STATUS"] = np.where(df["SMQ040"].isin([1, 2]), 2.0, np.where((df["SMQ020"] == 1) & (df["SMQ040"] == 3), 1.0,
                                    np.where(df["SMQ020"] == 2, 0.0, np.nan)))
    train = df[df["CYCLE"] != nhanes.TEST_CYCLE].reset_index(drop=True)
    params = {k: v for k, v in json.loads(Path("reports/best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    base = list(CORE_FEATURES)
    kept = [c for cols in GROUPS.values() for c in cols]
    sets: dict[str, list[str]] = {"original inputs": base}
    sets.update({f"+ {name}": base + cols for name, cols in GROUPS.items()})
    sets["all adopted groups"] = base + kept
    sets.update({f"adopted + {name}": base + kept + cols for name, cols in NOT_ADOPTED.items()})
    cycles = sorted(train["CYCLE"].unique())
    per_fold: dict[str, list[float]] = {name: [] for name in sets}
    for held in cycles:
        fit, val = train[train["CYCLE"] != held].reset_index(drop=True), train[train["CYCLE"] == held].reset_index(drop=True)
        yfit, yval = fit[list(TARGETS)].astype(int), val[list(TARGETS)].astype(int)
        for name, cols in sets.items():
            features.BASE_FEATURES[:] = cols
            aucs = []
            for t in TARGETS:
                cols_t = [c for c in features.select_features(t, "strict") if c in fit.columns]  # strict: no label-defining column
                clf = xgb_factory(params)().fit(fit[cols_t], yfit[t])
                aucs.append(roc_auc_score(yval[t], clf.predict_proba(val[cols_t])[:, 1]))
            per_fold[name].append(float(np.mean(aucs)))
        print(f"held-out cycle {held} done", flush=True)
    reference = np.array(per_fold["original inputs"])
    result = {}
    for name, scores in per_fold.items():
        gain = np.array(scores) - reference
        result[name] = {"mean_macro_auroc": float(np.mean(scores)), "per_cycle": dict(zip(cycles, map(float, scores), strict=True)),
                        "mean_gain_vs_original": float(gain.mean()), "cycles_improved": int((gain > 0).sum()), "n_cycles": len(cycles)}
        print(f"{name:34s} mean macro AUROC {np.mean(scores):.4f}  gain {gain.mean():+.4f}  improved in {int((gain > 0).sum())}/{len(cycles)} cycles")
    out.write_text(json.dumps({"validation": "leave-one-cycle-out over the training cycles", "model": "independent XGBoost, "
                               "reports/best_params.json", "sets": result}, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
