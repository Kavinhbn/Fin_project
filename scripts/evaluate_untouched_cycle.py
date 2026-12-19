r"""Score the frozen pipeline ONCE on an untouched NHANES cycle (2021-2023, cycle "L"). Plan: paper/PROTOCOL_UNTOUCHED_CYCLE_2021_23.md.

Models are trained on cycles D-I (2005-2016) only, exactly like the shipped bundles, with the hyper-parameters of reports/best_params.json.
Nothing is tuned, selected or adjusted using cycle L. Cycle J is scored with the same code as a reference.

  --target L   score cycle L (and J as the reference).   --target J   dry run: cycle L is never read (tests the code).
  --check-data-only   build the data and print label-free harmonisation checks, no models.

Colab:  upload this file, then   !python evaluate_untouched_cycle.py
It clones the public repository if it is not next to it, downloads the CDC files (public) and prints a block between the
PASTE FROM HERE / PASTE TO HERE lines. Expect roughly 20-30 minutes on the free CPU. Refuses to overwrite an existing --out.
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from functools import reduce
from pathlib import Path
from typing import Any

REPO_URL = "https://github.com/Kavinhbn/Fin_project"


def find_or_clone_repo() -> Path:
    here = Path(__file__).resolve().parent
    for cand in (here.parent, Path.cwd(), Path.cwd() / "Fin_project"):
        if (cand / "data_preprocessing" / "nhanes.py").exists():
            return cand
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "Fin_project"], check=True)
    return Path.cwd() / "Fin_project"


ROOT = find_or_clone_repo()
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common.config import SEED, TARGETS, set_global_seed
from data_preprocessing import features, nhanes
from data_preprocessing.labels import build_labels
from models.cascade import CascadeModel, IndependentModel, xgb_factory
from models.conformal import ConformalSets, covariate_shift_weights
from models.evaluate import expected_calibration_error

RAW = ROOT / "data" / "raw"
RAW_L = ROOT / "data" / "raw_2021"
L_COMPONENTS = ["DEMO", "BMX", "BPXO", "GHB", "GLU", "TCHOL", "HDL", "TRIGLY", "DIQ", "BPQ", "MCQ", "SMQ", "BIOPRO", "CBC", "ALB_CR"]
WEIGHT_COLS = ["WTMEC2YR", "SDMVPSU", "SDMVSTRA"]
LABEL = {"diabetes": "Diabetes", "hypertension": "Hypertension", "cvd": "CVD"}
BIOPRO_COLS = ["LBXSCR", "LBXSUA", "LBXSATSI", "LBXSASSI", "LBXSGTSI", "LBXSAL", "LBXSBU"]
# CDC BIOPRO_L bridging study (Cobas 8000 vs Cobas 6000), the equation that maps a Cobas 8000 value to the Cobas 6000 scale:
# Y(6000) = intercept + slope * X(8000). Adjusted only where CDC's rule applies (slope or intercept significant): ALT, GGT, BUN.
# Creatinine, uric acid, AST and albumin are "Adjustment Not Recommended" and are left unchanged. (slope, intercept)
COBAS8000_TO_6000: dict[str, tuple[float, float]] = {"LBXSATSI": (1.035, -1.529), "LBXSGTSI": (0.9444, 0.9735),
                                                      "LBXSBU": (1.021, 0.09386)}

FULL = list(features.BASE_FEATURES)  # the 27 production inputs; copied before anything mutates features.BASE_FEATURES
NO_LONGER_ASKED = ["FAM_HEART_ATTACK", "FAM_DIABETES", "VIGOROUS_ACTIVITY"]
MEASUREMENT_CHANGED = ["LBXTR", "LBDLDL", "BPXPLS"]
V1 = [c for c in FULL if c not in NO_LONGER_ASKED]
V2 = [c for c in V1 if c not in MEASUREMENT_CHANGED]
ORIGINAL = [c for c in features.CORE_FEATURES if c not in NO_LONGER_ASKED]
MODELS: dict[str, tuple[list[str], str]] = {
    "cascade V1": (V1, "cascade"), "logistic V1": (V1, "lr"), "random forest V1": (V1, "rf"),
    "xgboost independent V1": (V1, "xgb"), "cascade ORIGINAL": (ORIGINAL, "cascade"), "cascade FULL": (FULL, "cascade"),
    "cascade V2": (V2, "cascade"),
}
PAIRS = [("cascade V1", "logistic V1"), ("cascade V1", "random forest V1"), ("cascade V1", "xgboost independent V1"),
         ("cascade V1", "cascade ORIGINAL"), ("cascade FULL", "cascade V1"), ("cascade V1", "cascade V2")]
PAIR_MEANING = {("cascade V1", "cascade ORIGINAL"): "claim 2: extended inputs vs original inputs",
                ("cascade V1", "logistic V1"): "claim 1: cascade vs logistic regression",
                ("cascade V1", "random forest V1"): "claim 1: cascade vs random forest",
                ("cascade V1", "xgboost independent V1"): "cascade vs independent XGBoost (expected ~0)",
                ("cascade FULL", "cascade V1"): "cost of the 3 empty inputs (FULL minus V1)",
                ("cascade V1", "cascade V2"): "value of triglyceride/LDL/pulse (V1 minus V2)"}


# ------------------------------------------------------------------------------------------------ data
def ensure_files(items: list[tuple[str, str, int]], dest: Path) -> None:
    url = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{comp}_{letter}.xpt"
    dest.mkdir(parents=True, exist_ok=True)
    todo = [(c, letter, y) for c, letter, y in items
            if not ((dest / f"{c}_{letter}.xpt").exists() and (dest / f"{c}_{letter}.xpt").stat().st_size > 0)]
    if todo:
        print(f"downloading {len(todo)} CDC files into {dest.name} ...", flush=True)
    failed = 0
    for i, (c, letter, year) in enumerate(todo, 1):
        ok = False
        for attempt in range(3):
            try:
                req = urllib.request.Request(url.format(year=year, comp=c, letter=letter), headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=90) as r:
                    (dest / f"{c}_{letter}.xpt").write_bytes(r.read())
                ok = True
                break
            except (urllib.error.URLError, TimeoutError, OSError):
                time.sleep(2 * (attempt + 1))
        failed += not ok
        if i % 25 == 0:
            print(f"  {i}/{len(todo)}", flush=True)
    if failed:
        raise SystemExit(f"{failed} CDC downloads failed - run again")


def cobas8000_to_6000(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col, (slope, intercept) in COBAS8000_TO_6000.items():
        out[col] = slope * out[col] + intercept
    return out


def build_cycle_l(raw: Path) -> pd.DataFrame:
    """Cycle L (2021-2023) in the same column layout as the earlier cycles; see the protocol for each mapping."""
    def read(comp: str, cols: list[str]) -> pd.DataFrame:
        df = pd.read_sas(raw / f"{comp}_L.xpt", format="xport").drop_duplicates("SEQN")
        if absent := [c for c in cols if c not in df.columns]:
            raise ValueError(f"{comp}_L is missing {absent}")
        return df[["SEQN", *cols]]

    parts = [
        read("DEMO", ["RIAGENDR", "RIDAGEYR", "RIDRETH1", "DMDEDUC2", "INDFMPIR", *WEIGHT_COLS]),
        read("BMX", ["BMXBMI"]),
        read("BPXO", ["BPXOSY1", "BPXOSY2", "BPXOSY3", "BPXODI1", "BPXODI2", "BPXODI3", "BPXOPLS1", "BPXOPLS2", "BPXOPLS3"]),
        read("GHB", ["LBXGH"]), read("GLU", ["LBXGLU"]), read("TCHOL", ["LBXTC"]), read("HDL", ["LBDHDD"]),
        read("TRIGLY", ["LBXTLG", "LBDLDL"]),
        read("DIQ", ["DIQ010", "DIQ050", "DIQ070"]), read("BPQ", ["BPQ020", "BPQ150"]),
        read("MCQ", ["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"]), read("SMQ", ["SMQ020"]),
        read("BIOPRO", BIOPRO_COLS), read("CBC", ["LBXWBCSI", "LBXHGB", "LBXPLTSI", "LBXRDW"]),
        read("ALB_CR", ["URDACT", "URXUMA", "URXUCR"]),
    ]
    df = reduce(lambda a, b: a.merge(b, on="SEQN", how="left"), parts)
    df["BPXPLS"] = df[["BPXOPLS1", "BPXOPLS2", "BPXOPLS3"]].mean(axis=1)
    df["LBXTR"] = df["LBXTLG"]
    df["BPQ040A"] = df["BPQ150"]
    for gone in ("MCQ300A", "MCQ300C", "PAQ605"):
        df[gone] = np.nan
    df = cobas8000_to_6000(df)
    df["CYCLE"] = "L"
    return df


def build_l_dataset(raw: Path) -> pd.DataFrame:
    df = build_cycle_l(raw)
    df = df[df["RIDAGEYR"] >= nhanes.MIN_AGE].reset_index(drop=True)
    return nhanes.recode(build_labels(df))


def build_reference_dataset() -> pd.DataFrame:
    nhanes.COMPONENTS["DEMO"] = nhanes.COMPONENTS["DEMO"] + [c for c in WEIGHT_COLS if c not in nhanes.COMPONENTS["DEMO"]]
    nhanes.INSTRUMENT_CHANGE_CYCLES = ("J", "L")  # the analyzer-scale conversion of the paper applies to J and to (bridged) L
    return nhanes.build_dataset(RAW)


def shift_table(train: pd.DataFrame, j: pd.DataFrame, target: pd.DataFrame | None) -> pd.DataFrame:
    rows = {}
    for c in FULL:
        row = {"missing D-I": train[c].isna().mean(), "missing J": j[c].isna().mean(),
               "median I": train.loc[train["CYCLE"] == "I", c].median(), "median J": j[c].median()}
        if target is not None:
            row.update({"missing L": target[c].isna().mean(), "median L": target[c].median()})
        rows[c] = row
    return pd.DataFrame(rows).T


def check_data(df: pd.DataFrame, target: pd.DataFrame | None) -> list[str]:
    train, j = df[~df["CYCLE"].isin(["J", "L"])], df[df["CYCLE"] == "J"]
    out = ["[data] label-free harmonisation checks", ""]
    adults = df[df["CYCLE"] != "L"]
    told_no_med = int(((adults["BPQ040A"] == 1) & (adults["BPQ020"] != 1)).sum())
    out.append(f"BP medication (BPQ040A) answered yes while 'ever told high BP' is not yes, cycles D-J: {told_no_med} of {len(adults):,} adults "
               "(0 means the medication item adds nothing to the hypertension label, so BPQ150 as its replacement cannot matter)")
    if target is not None:
        out += ["", f"cycle L adults: {len(target):,}; missing weights: {int(target[WEIGHT_COLS].isna().any(axis=1).sum())}",
                "label prevalence, J vs L (unweighted): " + ", ".join(f"{LABEL[t]} {j[t].mean():.1%} vs {target[t].mean():.1%}" for t in TARGETS)]
    tbl = shift_table(train, j, target)
    pd.set_option("display.width", 140)
    out += ["", "inputs: share missing and median (L is after the CDC bridging + cycle-J conversion)", tbl.round(3).to_string()]
    return out


# ------------------------------------------------------------------------------------------------ models and metrics
def lr_factory():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))


def rf_factory():
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=300, min_samples_leaf=10, n_jobs=-1, random_state=SEED))


def fit_models(train: pd.DataFrame, ytr: pd.DataFrame, params: dict[str, Any]) -> dict[str, Any]:
    xgb = xgb_factory(params)
    fitted: dict[str, Any] = {}
    t0 = time.time()
    for name, (cols, kind) in MODELS.items():
        features.BASE_FEATURES[:] = cols
        model = {"cascade": lambda: CascadeModel(xgb, "strict"), "xgb": lambda: IndependentModel(xgb, "strict"),
                 "lr": lambda: IndependentModel(lr_factory, "strict", calibrate=False),
                 "rf": lambda: IndependentModel(rf_factory, "strict")}[kind]()
        fitted[name] = model.fit(train, ytr)
        print(f"  fitted {name} ({time.time() - t0:.0f}s)", flush=True)
    features.BASE_FEATURES[:] = FULL
    return fitted


def ci95(v: np.ndarray) -> list[float]:
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def rao_wu_weights(w: np.ndarray, strata: np.ndarray, psu: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One Rao-Wu rescaled-bootstrap replicate (n-1 PSUs drawn per stratum, weights scaled by n/(n-1) x times drawn)."""
    out = w.astype(float).copy()
    for h in np.unique(strata):
        in_h = strata == h
        units = np.unique(psu[in_h])
        n = len(units)
        if n < 2:
            continue
        drawn = rng.choice(units, size=n - 1, replace=True)
        factor = {u: n / (n - 1) * int((drawn == u).sum()) for u in units}
        out[in_h] *= np.array([factor[u] for u in psu[in_h]])
    return out


def score_models(yv: np.ndarray, preds: dict[str, pd.DataFrame], draws: list[np.ndarray]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Per-label and macro AUROC with bootstrap CIs for every model, and the paired macro differences (same resamples)."""
    models: dict[str, Any] = {}
    macro_boot: dict[str, np.ndarray] = {}
    for m, p in preds.items():
        pv = p.to_numpy()
        per_boot = np.array([[roc_auc_score(yv[d, j], pv[d, j]) for d in draws] for j in range(len(TARGETS))])
        point = [float(roc_auc_score(yv[:, j], pv[:, j])) for j in range(len(TARGETS))]
        macro_boot[m] = per_boot.mean(axis=0)
        models[m] = {**{t: {"auroc": point[j], "ci95": ci95(per_boot[j])} for j, t in enumerate(TARGETS)},
                     "macro": {"auroc": float(np.mean(point)), "ci95": ci95(per_boot.mean(axis=0))}}
    paired: dict[str, Any] = {}
    for a, b in PAIRS:
        lo, hi = ci95(macro_boot[a] - macro_boot[b])
        paired[f"{a} minus {b}"] = {"meaning": PAIR_MEANING[(a, b)], "difference": models[a]["macro"]["auroc"] - models[b]["macro"]["auroc"],
                                    "ci95": [lo, hi], "interval_excludes_zero": bool(lo > 0 or hi < 0)}
    return models, paired


def complete_exam(df: pd.DataFrame) -> np.ndarray:
    """Adults with a measured BMI, a measured HbA1c or glucose, and a measured blood pressure (declared before scoring, see protocol)."""
    return (df["BMXBMI"].notna() & (df["LBXGH"].notna() | df["LBXGLU"].notna()) & df["SBP_MEAN"].notna()).to_numpy()


def evaluate_cycle(name: str, df: pd.DataFrame, train: pd.DataFrame, ytr: pd.DataFrame, fitted: dict[str, Any], boot: int) -> dict[str, Any]:
    y = df[list(TARGETS)].astype(int)
    yv = y.to_numpy()
    preds = {m: model.predict_proba(df)[list(TARGETS)] for m, model in fitted.items()}
    rng = np.random.default_rng(SEED)
    draws = [rng.integers(0, len(df), len(df)) for _ in range(boot)]
    w = df["WTMEC2YR"].to_numpy(dtype=float)
    res: dict[str, Any] = {"cycle": name, "n": len(df), "prevalence": {}, "models": {}, "paired": {}, "calibration_cascade_V1": {}}
    for j, t in enumerate(TARGETS):
        res["prevalence"][t] = {"unweighted": float(yv[:, j].mean()), "weighted": float(np.average(yv[:, j], weights=w))}
    res["models"], res["paired"] = score_models(yv, preds, draws)
    keep = complete_exam(df)
    sub_rng = np.random.default_rng(SEED + 1)
    sub_draws = [sub_rng.integers(0, int(keep.sum()), int(keep.sum())) for _ in range(boot)]
    sub_models, sub_paired = score_models(yv[keep], {m: p[keep] for m, p in preds.items()}, sub_draws)
    res["complete_exam_subset"] = {"n": int(keep.sum()), "share_of_adults": float(keep.mean()), "models": sub_models, "paired": sub_paired}
    pv = preds["cascade V1"].to_numpy()
    for j, t in enumerate(TARGETS):
        res["calibration_cascade_V1"][t] = {"mean_predicted": float(pv[:, j].mean()), "observed": float(yv[:, j].mean()),
                                            "ece": expected_calibration_error(yv[:, j], pv[:, j]),
                                            "brier": float(brier_score_loss(yv[:, j], pv[:, j]))}
    model = fitted["cascade V1"]
    used = sorted({c for cols in model.columns_.values() for c in cols} & set(train.columns))
    weights, new_weight = covariate_shift_weights(train[used], df[used])
    plain = ConformalSets(0.1).fit(model.oof_, ytr).evaluate(preds["cascade V1"], y)
    reweighted = ConformalSets(0.1).fit(model.oof_, ytr, weights, new_weight).evaluate(preds["cascade V1"], y)
    res["conformal_cascade_V1"] = {"plain": plain, "reweighted_to_this_cycle": reweighted}
    # survey-weighted macro AUROC (exam weight; Rao-Wu design-based bootstrap), cascade V1 and logistic V1
    strata, psu = df["SDMVSTRA"].to_numpy(), df["SDMVPSU"].to_numpy()
    reps = [rao_wu_weights(w, strata, psu, np.random.default_rng(SEED + k)) for k in range(max(boot // 2, 20))]
    survey: dict[str, Any] = {}
    rep_macro: dict[str, np.ndarray] = {}
    for m in ("cascade V1", "logistic V1"):
        pm = preds[m].to_numpy()
        rep_macro[m] = np.array([np.mean([roc_auc_score(yv[:, j], pm[:, j], sample_weight=r) for j in range(len(TARGETS))]) for r in reps])
        survey[m] = {"weighted_macro_auroc": float(np.mean([roc_auc_score(yv[:, j], pm[:, j], sample_weight=w) for j in range(len(TARGETS))])),
                     "ci95": ci95(rep_macro[m])}
    diff = rep_macro["cascade V1"] - rep_macro["logistic V1"]
    survey["cascade V1 minus logistic V1"] = {"difference": survey["cascade V1"]["weighted_macro_auroc"] - survey["logistic V1"]["weighted_macro_auroc"],
                                              "ci95": ci95(diff)}
    res["survey_weighted"] = survey
    return res


def show(res: dict[str, Any]) -> list[str]:
    prevalence = ", ".join(f"{LABEL[t]} {v['unweighted']:.1%} -> {v['weighted']:.1%}" for t, v in res["prevalence"].items())
    out = [f"=== cycle {res['cycle']} (n = {res['n']:,}) ===", f"prevalence, unweighted -> survey-weighted: {prevalence}", "",
           "AUROC [95% CI] (macro = mean of the three):"]
    for m, v in res["models"].items():
        cells = "  ".join(f"{LABEL[t][:4]} {v[t]['auroc']:.3f}" for t in TARGETS)
        out.append(f"  {m:24s} macro {v['macro']['auroc']:.3f} [{v['macro']['ci95'][0]:.3f}, {v['macro']['ci95'][1]:.3f}]   {cells}")
    out += ["", "Paired macro-AUROC differences (95% CI; * = interval excludes 0):"]
    for k, v in res["paired"].items():
        out.append(f"  {v['difference']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]{'*' if v['interval_excludes_zero'] else ' '}  {k}  ({v['meaning']})")
    sub = res["complete_exam_subset"]
    sens = (f"Sensitivity, complete-exam adults only (BMI, HbA1c or glucose, and BP all measured): n = {sub['n']:,} "
            f"({sub['share_of_adults']:.0%} of adults)")
    out += ["", sens]
    for m in ("cascade V1", "logistic V1", "random forest V1", "cascade ORIGINAL"):
        v = sub["models"][m]["macro"]
        out.append(f"  {m:24s} macro {v['auroc']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]")
    for k in ("cascade V1 minus logistic V1", "cascade V1 minus random forest V1", "cascade V1 minus cascade ORIGINAL"):
        v = sub["paired"][k]
        out.append(f"  {v['difference']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]{'*' if v['interval_excludes_zero'] else ' '}  {k}")
    out += ["", "Calibration of cascade V1 (mean predicted vs observed; ECE; Brier), no recalibration:"]
    out += [f"  {LABEL[t]:13s} {v['mean_predicted']:.3f} vs {v['observed']:.3f}   ECE {v['ece']:.3f}   Brier {v['brier']:.3f}"
            for t, v in res["calibration_cascade_V1"].items()]
    out += ["", "Conformal sets of cascade V1, target coverage 0.90 per label:"]
    for key, label in (("plain", "plain calibration"), ("reweighted_to_this_cycle", "re-weighted to this cycle")):
        c = res["conformal_cascade_V1"][key]
        out.append(f"  {label:26s} coverage " + ", ".join(f"{LABEL[t][:4]} {c['coverage_per_label'][t]:.3f}" for t in TARGETS) +
                   f" | joint {c['coverage_joint']:.3f} | uncertain " + ", ".join(f"{c['uncertain_rate'][t]:.1%}" for t in TARGETS))
    s = res["survey_weighted"]
    out += ["", "Survey-weighted macro AUROC (exam weight, Rao-Wu CI):"]
    out += [f"  {m:30s} {v['weighted_macro_auroc']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]" for m, v in s.items() if "weighted_macro_auroc" in v]
    d = s["cascade V1 minus logistic V1"]
    out.append(f"  cascade V1 minus logistic V1   {d['difference']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]")
    return out


# ------------------------------------------------------------------------------------------------ main
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=["L", "J"], default="L", help="J = dry run; cycle L is not read at all")
    parser.add_argument("--boot", type=int, default=1000)
    parser.add_argument("--quick", action="store_true", help="tiny run to test the code; numbers are not for reporting")
    parser.add_argument("--check-data-only", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    started = datetime.now(timezone.utc)
    out_path = args.out or ROOT / "reports" / f"untouched_cycle_{args.target}_{started:%Y%m%d_%H%M%S}.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists; refusing to overwrite (pass a new --out)")
    boot = 20 if args.quick else args.boot
    logging.disable(logging.WARNING)
    set_global_seed()
    ensure_files([(c, letter, int(years.split("-")[0])) for letter, years in nhanes.CYCLES.items() for c in nhanes.COMPONENTS], RAW)
    if args.target == "L":
        ensure_files([(c, "L", 2021) for c in L_COMPONENTS], RAW_L)
    df = build_reference_dataset()
    target_l = build_l_dataset(RAW_L) if args.target == "L" else None
    train = df[~df["CYCLE"].isin(["J"])].reset_index(drop=True)
    j = df[df["CYCLE"] == "J"].reset_index(drop=True)
    env = (f"python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, "
           f"scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}")
    header = ["=== PASTE FROM HERE ===", f"target: {args.target} | environment: {env}"]
    if args.quick:
        header.append("QUICK MODE: tiny run to test the code. Do NOT report these numbers.")
    if args.check_data_only:
        print("\n".join([*header, *check_data(df, target_l), "=== PASTE TO HERE ==="]))
        return
    params = {k: v for k, v in json.loads((ROOT / "reports" / "best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    ytr = train[list(TARGETS)].astype(int)
    print(f"training on cycles {sorted(train['CYCLE'].unique())} ({len(train):,} adults) ...", flush=True)
    fitted = fit_models(train, ytr, params)
    cycles = [("J", j)] + ([("L", target_l)] if target_l is not None else [])
    results = {name: evaluate_cycle(name, frame, train, ytr, fitted, boot) for name, frame in cycles}
    notes = [f"inputs: V1 = {len(V1)} (production minus the 3 no longer asked), V2 = {len(V2)}, ORIGINAL = {len(ORIGINAL)}, FULL = {len(FULL)}",
             "training cycles D-I only; hyper-parameters reports/best_params.json; protocol paper/PROTOCOL_UNTOUCHED_CYCLE_2021_23.md"]
    lines = [*header, *notes, ""]
    for name, _ in cycles:
        lines += [*show(results[name]), ""]
    if target_l is not None:
        gone = [c for c in FULL if target_l[c].isna().all()]
        lines.append(f"inputs entirely missing in L: {gone}")
    lines.append("=== PASTE TO HERE ===")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"run_at": started.isoformat(timespec="seconds"), "quick_mode": args.quick, "target": args.target,
                                    "bootstrap_resamples": boot, "results": results}, indent=1))
    print("\n".join(lines))
    print(f"\n(full details written to {out_path})")


if __name__ == "__main__":
    main()
