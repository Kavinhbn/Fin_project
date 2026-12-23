r"""Add the blank-aware + 60+ conformal thresholds to the committed STRICT bundle (the model and the shipped `conformal` object are untouched).

Adoption record (see paper/PROTOCOL_MASK_AWARE_CONFORMAL.md, section "Decision record"): by the protocol's own rules nothing was adopted
(statement 3 failed by 0.003); the "blank-aware + 60+" variant is switched on afterwards, on the owner's go-ahead, as a disclosed
post-hoc choice. This script builds exactly the variant that was scored on cycle J, for all 256 patterns, and then re-scores J as a
check that the stored thresholds reproduce the numbers of reports/mask_conformal_20261222_172423.json.

Run from the repository root:  .venv\Scripts\python scripts\add_masked_conformal_to_bundle.py
Refuses to run when the bundle already holds `conformal_masked` (pass --replace to rebuild).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import _bootstrap  # noqa: F401  (repo root on sys.path)
import joblib
import numpy as np
from evaluate_mask_conformal import BUNDLE, NESTED, NESTED_PATTERN, calibrate, log, summarise
from models.conformal_masked import N_PATTERNS, mask_frame
from models.train import split

from common.config import TARGETS, set_global_seed
from data_preprocessing.nhanes import build_dataset

ROOT = Path(__file__).resolve().parents[1]
VARIANT = "blank-aware + 60+"
STAGE2_REPORT = ROOT / "reports" / "mask_conformal_20261222_172423.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replace", action="store_true", help="rebuild even if the bundle already holds conformal_masked")
    args = ap.parse_args()
    logging.disable(logging.WARNING)
    set_global_seed()
    bundle = joblib.load(BUNDLE)
    if "conformal_masked" in bundle and not args.replace:
        raise SystemExit("the strict bundle already holds conformal_masked; pass --replace to rebuild it")
    params = {k: v for k, v in json.loads((ROOT / "reports" / "best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    train, jtest = split(build_dataset(ROOT / "data" / "raw"))
    patterns = list(range(N_PATTERNS))
    log(f"calibrating {len(patterns)} patterns on {len(train):,} adults (cycles D-I); weights toward the unlabeled features of cycle J")
    models, info = calibrate(train, jtest, params, patterns, 5, None)
    masked = models[VARIANT]
    bundle["conformal_masked"] = masked
    bundle["conformal_masked_info"] = {
        "variant": VARIANT, "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "calibration": info,
        "protocol": "paper/PROTOCOL_MASK_AWARE_CONFORMAL.md", "scored_once_on_cycle_J": STAGE2_REPORT.name,
        "adoption": "post hoc: statement 3 of the protocol failed by 0.003; switched on by the owner's decision, disclosed",
        "partly_filled_groups": "a group counts as blank only when ALL its inputs are blank; partly filled groups were not tested",
    }
    # Check: the stored object must reproduce the scored variant on cycle J (strict model, committed).
    model = bundle["model"]
    Y, age = jtest[list(TARGETS)].astype(int), jtest["RIDAGEYR"].to_numpy()
    ref = json.loads(STAGE2_REPORT.read_text(encoding="utf-8"))["results"][VARIANT]
    worst = 0.0
    for s in NESTED:
        p = NESTED_PATTERN[s]
        got = summarise(masked.sets(model.predict_proba(mask_frame(jtest, p)), p, age), Y)
        for t in TARGETS:
            worst = max(worst, abs(got["coverage"][t] - ref[str(p)]["coverage"][t]), abs(got["uncertain"][t] - ref[str(p)]["uncertain"][t]))
        print(f"  {s} coverage " + " / ".join(f"{got['coverage'][t]:.3f}" for t in TARGETS)
              + "  uncertain " + " / ".join(f"{100 * got['uncertain'][t]:.1f}%" for t in TARGETS))
    print(f"largest difference from the scored report (coverage or uncertain share): {worst:.4f}")
    if worst > 0.003:
        raise SystemExit("the rebuilt thresholds do not reproduce the scored variant (> 0.003); the bundle was NOT written")
    joblib.dump(bundle, BUNDLE)
    log(f"written {BUNDLE}")
    np.seterr(all="ignore")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
