r"""Does conformal coverage hold on a later cycle? Plain calibration vs covariate-shift-weighted calibration.

For each held-out cycle X in G, H, I, J (strict mode): train the cascade on the cycles before X, calibrate class-conditional
conformal sets (alpha = 0.1) on its out-of-fold predictions, and measure coverage on X. "weighted" re-weights the calibration
rows with `covariate_shift_weights` computed from the FEATURES of X only (no labels), so nothing about X's outcomes is used to
calibrate. The weighted rule was fixed in advance from the theory of conformal prediction under covariate shift (Tibshirani
et al., 2019); the earlier cycles G, H, I are the place to check it does no harm, and J is the cycle the paper reports.

Usage: .venv\Scripts\python scripts\evaluate_conformal_shift.py [--out reports/conformal_shift.json]
Refuses to overwrite an existing --out.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import _bootstrap  # noqa: F401  (repo root on sys.path)
import numpy as np

from common.config import TARGETS, set_global_seed
from data_preprocessing.features import select_features
from data_preprocessing.nhanes import build_dataset
from models.cascade import CascadeModel, xgb_factory
from models.conformal import ConformalSets, covariate_shift_weights

ORDER = "DEFGHIJ"
ALPHA = 0.1


def summarise(report: dict) -> dict[str, object]:
    return {"coverage": report["coverage_per_label"], "uncertain": report["uncertain_rate"],
            "joint_coverage": report["coverage_joint"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="reports/conformal_shift.json")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists; refusing to overwrite (pass a new --out)")
    logging.disable(logging.WARNING)
    set_global_seed()
    df = build_dataset()
    params = {k: v for k, v in json.loads(Path("reports/best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    used = sorted({c for t in TARGETS for c in select_features(t, "strict")})
    origins: dict[str, object] = {}
    for held in "GHIJ":
        earlier = ORDER[: ORDER.index(held)]
        train = df[df["CYCLE"].isin(list(earlier))].reset_index(drop=True)
        test = df[df["CYCLE"] == held].reset_index(drop=True)
        ytr, yte = train[list(TARGETS)].astype(int), test[list(TARGETS)].astype(int)
        model = CascadeModel(xgb_factory(params), "strict").fit(train, ytr)
        proba = model.predict_proba(test)
        plain = ConformalSets(ALPHA).fit(model.oof_, ytr)
        weights, new_weight = covariate_shift_weights(train[used], test[used])
        weighted = ConformalSets(ALPHA).fit(model.oof_, ytr, weights, new_weight)
        origins[held] = {"train_cycles": earlier, "n_train": len(train), "n_test": len(test),
                         "prevalence_train": {t: float(ytr[t].mean()) for t in TARGETS},
                         "prevalence_test": {t: float(yte[t].mean()) for t in TARGETS},
                         "median_age_train": float(train["RIDAGEYR"].median()), "median_age_test": float(test["RIDAGEYR"].median()),
                         "plain": summarise(plain.evaluate(proba, yte)), "weighted": summarise(weighted.evaluate(proba, yte)),
                         "effective_calibration_size": weighted.effective_n_}
        cov_p = np.round([origins[held]["plain"]["coverage"][t] for t in TARGETS], 3)  # type: ignore[index]
        cov_w = np.round([origins[held]["weighted"]["coverage"][t] for t in TARGETS], 3)  # type: ignore[index]
        print(f"cycle {held}: plain {cov_p} weighted {cov_w}", flush=True)
    out.write_text(json.dumps({"alpha": ALPHA, "mode": "strict", "targets": list(TARGETS), "origins": origins}, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
