"""Fit the screening model on cycles D-I and write models/artifacts/screening/bundle.joblib.

Usage (after the screening protocol was scored, see reports/screening_model_*.json):
    .venv\\Scripts\\python -m models.package_screening
The numbers in the card are read from those reports, never typed here. Cycle J is used only to report calibration of the packaged model.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

from common.config import set_global_seed
from data_preprocessing.nhanes import build_dataset
from models.evaluate import expected_calibration_error
from models.screening import SCREENING_DISEASES, ScreeningModel, knows_diagnosis
from models.train import split

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger(__name__)
ARTIFACT = ROOT / "models" / "artifacts" / "screening" / "bundle.joblib"
VERSION = "xgb-screening-nhanes-v1"


def newest(prefix: str, exclude: str = "\0") -> dict:
    for p in sorted((ROOT / "reports").glob(f"{prefix}_*.json"), reverse=True):
        if exclude in p.name:
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if not d.get("quick_mode"):
            return {"file": p.name, **d}
    raise FileNotFoundError(f"no full reports/{prefix}_*.json")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    set_global_seed()
    params = {k: v for k, v in json.loads((ROOT / "reports" / "best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    train, test = split(build_dataset(ROOT / "data" / "raw"))
    model = ScreeningModel().fit(train, params)
    stage1, stage2 = newest("screening_model", exclude="_J_"), newest("screening_model_J")
    P = model.predict_proba(test)
    known = knows_diagnosis(test)
    check = {}
    for d in SCREENING_DISEASES:
        g = ~known[d].to_numpy()
        y, p = test.loc[g, d].astype(int).to_numpy(), P.loc[g, d].to_numpy()
        check[d] = {"auroc_on_cycle_J_comparison_set": float(roc_auc_score(y, p)), "ece_on_cycle_J": float(expected_calibration_error(y, p)),
                    "mean_predicted": float(np.mean(p)), "observed_share": float(np.mean(y)), "n": int(g.sum())}
        log.info("%s: AUROC %.3f, ECE %.3f, mean predicted %.3f vs observed %.3f (n=%d)", d, check[d]["auroc_on_cycle_J_comparison_set"],
                     check[d]["ece_on_cycle_J"], check[d]["mean_predicted"], check[d]["observed_share"], check[d]["n"])
    card = {
        "what": "chance that an adult who does not know they are ill has the disease (found by measurement); strict inputs; no uncertain flag",
        "trained_on": f"NHANES 2005-2016, adults without a known diagnosis ({int((~knows_diagnosis(train)['diabetes']).sum()):,} for diabetes)",
        "stage1_leave_one_cycle_out": {d: {k: stage1["results"][d][k] for k in ("auroc_A_shipped_design", "auroc_B_screening_model",
                                                                               "difference_B_minus_A", "difference_ci95")}
                                       for d in SCREENING_DISEASES} | {"report": stage1["file"]},
        "stage2_cycle_J_once": {d: {k: stage2["results"][d][k] for k in ("auroc_A_committed_model", "auroc_B_screening_model",
                                                                        "difference_B_minus_A", "difference_ci95")}
                                for d in SCREENING_DISEASES} | {"report": stage2["file"]},
        "calibration_check_cycle_J": check,
    }
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"version": VERSION, "model": model, "card": card}, ARTIFACT)
    log.info("written %s", ARTIFACT)


if __name__ == "__main__":
    main()
