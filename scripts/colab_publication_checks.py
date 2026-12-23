r"""Two publication checks that can be run on Google Colab (or locally); prints a block to paste back.

A) Survey-weighted performance (--only weights).  NHANES is a complex survey: the headline numbers in the paper treat every
   test patient as one equal draw. Here the held-out 2017-18 cycle is re-scored with the CDC exam weights (WTMEC2YR) so the
   numbers describe US adults, and confidence intervals use a design-based Rao-Wu rescaled bootstrap over strata and PSUs.
   Models: the paper's classifier-chain cascade, logistic regression, independent XGBoost, and an independent XGBoost
   TRAINED with the survey weights. Same training rows, same hyper-parameters (reports/best_params.json), test cycle scored once.

B) External check on a different survey (--brfss FILE).  The Kaggle "Diabetes Health Indicators" file is CDC BRFSS 2015
   (phone survey, self-reported, no lab values). Only five inputs exist in both data sets (age, sex, BMI, ever-smoked,
   education), so a REDUCED model is trained on NHANES with just those and scored on BRFSS. This tests whether a
   reduced model transports; it is NOT a re-test of the 0.856 headline, and the labels differ in definition (BRFSS
   "ever told" answers versus NHANES labels that also use measured blood pressure and HbA1c/glucose).

Colab use:  upload this file, then   !python colab_publication_checks.py --brfss /content/<the csv>   (the CSV is optional).
It clones the public repository by itself if it is not next to the repository, downloads the CDC files (~84 small files)
and prints everything between the PASTE FROM HERE / PASTE TO HERE lines. Expect roughly 15-25 minutes on the free CPU.
--quick runs a tiny version to test the code; its numbers are NOT for reporting.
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
from pathlib import Path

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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common.config import SEED, TARGETS, set_global_seed
from data_preprocessing import features, nhanes
from models.cascade import CascadeModel, IndependentModel, xgb_factory

RAW = ROOT / "data" / "raw"
WEIGHT_COLS = ["WTMEC2YR", "SDMVPSU", "SDMVSTRA"]
N_CYCLES = len(nhanes.CYCLES)
LABEL = {"diabetes": "Diabetes", "hypertension": "Hypertension", "cvd": "CVD"}
SHARED_INPUTS = ["RIDAGEYR", "SEX_MALE", "BMXBMI", "SMOKER", "EDUCATION"]
# BRFSS Age is a 13-level category (1 = 18-24, 2 = 25-29, ... 13 = 80+). Midpoints; category 1 is dropped because the
# NHANES adults start at 20. NHANES top-codes age at 80.
AGE_MID = {2: 27, 3: 32, 4: 37, 5: 42, 6: 47, 7: 52, 8: 57, 9: 62, 10: 67, 11: 72, 12: 77, 13: 80}
# BRFSS education 1 never/kindergarten, 2 grades 1-8, 3 grades 9-11, 4 grade 12/GED, 5 some college, 6 college graduate
# -> NHANES DMDEDUC2 1 <9th, 2 9-11th, 3 high school/GED, 4 some college, 5 college graduate+
EDU_MAP = {1: 1, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5}


# ------------------------------------------------------------------------------------------------ data
def ensure_nhanes() -> None:
    url = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{comp}_{letter}.xpt"
    RAW.mkdir(parents=True, exist_ok=True)
    todo = [(c, letter) for letter in nhanes.CYCLES for c in nhanes.COMPONENTS
            if not ((RAW / f"{c}_{letter}.xpt").exists() and (RAW / f"{c}_{letter}.xpt").stat().st_size > 0)]
    if todo:
        print(f"downloading {len(todo)} CDC files ...", flush=True)
    failed = 0
    for i, (c, letter) in enumerate(todo, 1):
        year = int(nhanes.CYCLES[letter].split("-")[0])
        dest, ok = RAW / f"{c}_{letter}.xpt", False
        for attempt in range(3):
            try:
                req = urllib.request.Request(url.format(year=year, comp=c, letter=letter), headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=90) as r:
                    dest.write_bytes(r.read())
                ok = True
                break
            except (urllib.error.URLError, TimeoutError, OSError):
                time.sleep(2 * (attempt + 1))
        failed += not ok
        if i % 25 == 0:
            print(f"  {i}/{len(todo)}", flush=True)
    if failed:
        raise SystemExit(f"{failed} CDC downloads failed - run again")


def lr_factory():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))


def best_params() -> dict:
    return {k: v for k, v in json.loads((ROOT / "reports" / "best_params.json").read_text()).items() if k != "cv_macro_auroc"}


def ci95(values: np.ndarray) -> list[float]:
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


# ------------------------------------------------------------------------------------------------ A) survey weights
def rao_wu_weights(w: np.ndarray, strata: np.ndarray, psu: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One Rao-Wu rescaled-bootstrap replicate: in each stratum with n PSUs draw n-1 PSUs with replacement and scale the
    weight of PSU j by n/(n-1) x (times drawn). Strata with a single PSU are left unchanged."""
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


def weighted_ece(y: np.ndarray, p: np.ndarray, w: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any() and w[m].sum() > 0:
            total += (w[m].sum() / w.sum()) * abs(np.average(y[m], weights=w[m]) - np.average(p[m], weights=w[m]))
    return float(total)


def run_weights(boot: int) -> dict:
    nhanes.COMPONENTS["DEMO"] = nhanes.COMPONENTS["DEMO"] + [c for c in WEIGHT_COLS if c not in nhanes.COMPONENTS["DEMO"]]
    df = nhanes.build_dataset(RAW)
    if df[WEIGHT_COLS].isna().any().any() or (df["WTMEC2YR"] <= 0).any():
        raise SystemExit("survey weights are missing or zero for some adults; cannot continue")
    train = df[df["CYCLE"] != nhanes.TEST_CYCLE].reset_index(drop=True)
    test = df[df["CYCLE"] == nhanes.TEST_CYCLE].reset_index(drop=True)
    ytr, yte = train[list(TARGETS)].astype(int), test[list(TARGETS)].astype(int)
    params = best_params()
    xgb = xgb_factory(params)
    t0 = time.time()
    models = {"cascade": CascadeModel(xgb, "strict"), "logistic": IndependentModel(lr_factory, "strict", calibrate=False),
              "xgboost_independent": IndependentModel(xgb, "strict")}
    preds: dict[str, pd.DataFrame] = {}
    for name, model in models.items():
        model.fit(train, ytr)
        preds[name] = model.predict_proba(test)
        print(f"  fitted {name} ({time.time() - t0:.0f}s)", flush=True)
    w_train = train["WTMEC2YR"].to_numpy() / N_CYCLES
    w_train = w_train / w_train.mean()
    weighted = {}
    for t in TARGETS:
        cols = [c for c in features.select_features(t, "strict") if c in train.columns]
        est = xgb().fit(train[cols], ytr[t], sample_weight=w_train)
        weighted[t] = est.predict_proba(test[cols])[:, 1]
    preds["xgboost_trained_with_weights"] = pd.DataFrame(weighted)
    print(f"  fitted xgboost_trained_with_weights ({time.time() - t0:.0f}s)", flush=True)

    w = test["WTMEC2YR"].to_numpy(dtype=float)
    strata, psu = test["SDMVSTRA"].to_numpy(), test["SDMVPSU"].to_numpy()
    rng = np.random.default_rng(SEED)
    reps = [rao_wu_weights(w, strata, psu, rng) for _ in range(boot)]
    y = yte.to_numpy()
    n_eff = float(w.sum() ** 2 / (w ** 2).sum())

    result: dict = {"test_cycle": nhanes.TEST_CYCLE, "n_test": len(test), "effective_n_under_weights": n_eff,
                    "replicates": boot, "weights": "WTMEC2YR (exam weight), Rao-Wu rescaled bootstrap over strata/PSUs",
                    "prevalence": {}, "models": {}, "paired": {}}
    for j, t in enumerate(TARGETS):
        weighted_rep = np.array([np.average(y[:, j], weights=r) for r in reps])
        result["prevalence"][t] = {"unweighted": float(y[:, j].mean()), "weighted": float(np.average(y[:, j], weights=w)),
                                   "weighted_ci95": ci95(weighted_rep)}
    auc_rep: dict[str, np.ndarray] = {}
    for name, p in preds.items():
        pv = p[list(TARGETS)].to_numpy()
        per_label = {}
        rep_by_label = np.array([[roc_auc_score(y[:, j], pv[:, j], sample_weight=r) for r in reps] for j in range(len(TARGETS))])
        auc_rep[name] = rep_by_label
        for j, t in enumerate(TARGETS):
            per_label[t] = {"unweighted_auroc": float(roc_auc_score(y[:, j], pv[:, j])),
                            "weighted_auroc": float(roc_auc_score(y[:, j], pv[:, j], sample_weight=w)),
                            "weighted_auroc_ci95": ci95(rep_by_label[j])}
        macro_w = float(np.mean([per_label[t]["weighted_auroc"] for t in TARGETS]))
        macro_u = float(np.mean([per_label[t]["unweighted_auroc"] for t in TARGETS]))
        per_label["macro"] = {"unweighted_auroc": macro_u, "weighted_auroc": macro_w,
                              "weighted_auroc_ci95": ci95(rep_by_label.mean(axis=0))}
        per_label["calibration_weighted"] = {
            t: {"mean_predicted": float(np.average(pv[:, j], weights=w)), "observed": float(np.average(y[:, j], weights=w)),
                "ece": weighted_ece(y[:, j], pv[:, j], w)} for j, t in enumerate(TARGETS)}
        result["models"][name] = per_label
    macro_rep = {n: a.mean(axis=0) for n, a in auc_rep.items()}
    for other in ("logistic", "xgboost_independent", "xgboost_trained_with_weights"):
        diff = macro_rep["cascade"] - macro_rep[other]
        point = result["models"]["cascade"]["macro"]["weighted_auroc"] - result["models"][other]["macro"]["weighted_auroc"]
        unweighted = result["models"]["cascade"]["macro"]["unweighted_auroc"] - result["models"][other]["macro"]["unweighted_auroc"]
        result["paired"][f"cascade minus {other}"] = {"weighted_difference": float(point), "weighted_ci95": ci95(diff),
                                                      "unweighted_difference": float(unweighted)}
    return result


def print_weights(r: dict) -> list[str]:
    head = (f"[A] SURVEY-WEIGHTED CHECK - held-out cycle {r['test_cycle']}, n = {r['n_test']:,}, "
            f"effective n under the weights = {r['effective_n_under_weights']:,.0f}, {r['replicates']} Rao-Wu replicates")
    out = [head, "", "Prevalence in the test cycle (unweighted -> weighted to US adults, 95% CI):"]
    for t, v in r["prevalence"].items():
        out.append(f"  {LABEL[t]:13s} {v['unweighted']:.1%} -> {v['weighted']:.1%}  [{v['weighted_ci95'][0]:.1%}, {v['weighted_ci95'][1]:.1%}]")
    out += ["", "AUROC, unweighted (as in the paper) -> survey-weighted [95% CI]:"]
    for name, m in r["models"].items():
        out.append(f"  {name}")
        for t in (*TARGETS, "macro"):
            v = m[t]
            lab = LABEL.get(t, "MACRO")
            out.append(f"    {lab:13s} {v['unweighted_auroc']:.3f} -> {v['weighted_auroc']:.3f}  "
                       f"[{v['weighted_auroc_ci95'][0]:.3f}, {v['weighted_auroc_ci95'][1]:.3f}]")
    out += ["", "Paired macro-AUROC difference, cascade minus other (unweighted -> weighted [95% CI]):"]
    for k, v in r["paired"].items():
        out.append(f"  {k:52s} {v['unweighted_difference']:+.4f} -> {v['weighted_difference']:+.4f}  "
                   f"[{v['weighted_ci95'][0]:+.4f}, {v['weighted_ci95'][1]:+.4f}]")
    cas = r["models"]["cascade"]["calibration_weighted"]
    out += ["", "Cascade calibration under the weights (mean predicted vs observed, weighted ECE):"]
    out += [f"  {LABEL[t]:13s} {v['mean_predicted']:.3f} vs {v['observed']:.3f}   ECE {v['ece']:.3f}" for t, v in cas.items()]
    return out


# ------------------------------------------------------------------------------------------------ B) BRFSS external check
def brfss_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Map the Kaggle BRFSS file to the five shared inputs and the labels it has. Returns (frame, notes)."""
    lower = {c.lower(): c for c in raw.columns}

    def col(name: str) -> pd.Series | None:
        return raw[lower[name.lower()]] if name.lower() in lower else None

    notes: list[str] = []
    parts = {n: col(n) for n in ("Age", "Sex", "BMI", "Smoker", "Education")}
    missing = [n for n, s in parts.items() if s is None]
    if missing:
        raise ValueError(f"BRFSS columns not found: {missing}; the file has {list(raw.columns)}")
    out = pd.DataFrame(index=raw.index)
    age = parts["Age"]
    if age.max() <= 13:
        out["RIDAGEYR"] = age.map(AGE_MID)
        notes.append("age: 13-level category mapped to the category midpoint; category 1 (18-24) dropped (NHANES adults start at 20)")
    else:
        out["RIDAGEYR"] = age
    sex_values = set(parts["Sex"].dropna().unique())
    out["SEX_MALE"] = parts["Sex"].astype(float) if sex_values <= {0, 1} else (parts["Sex"] == 1).astype(float)
    smoker_values = set(parts["Smoker"].dropna().unique())
    out["SMOKER"] = parts["Smoker"].astype(float) if smoker_values <= {0, 1} else (parts["Smoker"] == 1).astype(float)
    out["BMXBMI"] = parts["BMI"].astype(float)
    out["EDUCATION"] = parts["Education"].map(EDU_MAP)
    diabetes_3level, diabetes_binary = col("Diabetes_012"), col("Diabetes_binary")
    if diabetes_3level is not None:
        out["diabetes"] = (diabetes_3level == 2).astype(float)
        out["prediabetes"] = (diabetes_3level == 1).astype(bool)
        notes.append("diabetes: Diabetes_012 == 2 (prediabetes counted as NOT diabetes; a sensitivity row drops them)")
    elif diabetes_binary is not None:
        out["diabetes"] = (diabetes_binary == 1).astype(float)
        out["prediabetes"] = False
        notes.append("diabetes: only Diabetes_binary present (prediabetes is counted as diabetes there, and the balanced "
                     "70k file is not representative): treat the diabetes row as NOT comparable")
    if (high_bp := col("HighBP")) is not None:
        out["hypertension"] = (high_bp == 1).astype(float)
        notes.append("hypertension: HighBP = ever told high blood pressure (NHANES label also uses measured BP >= 140/90)")
    if (heart := col("HeartDiseaseorAttack")) is not None:
        stroke = col("Stroke")
        out["cvd"] = ((heart == 1) | (stroke == 1)).astype(float) if stroke is not None else (heart == 1).astype(float)
        notes.append("cvd: heart disease/attack" + (" or stroke" if stroke is not None else " only (no Stroke column)") +
                     " (NHANES label also includes heart failure and angina)")
    needs = {"diabetes": "Diabetes_012 or Diabetes_binary", "hypertension": "HighBP", "cvd": "HeartDiseaseorAttack"}
    notes += [f"{t}: NOT evaluated, the file has no {col} column" for t, col in needs.items() if t not in out]
    out = out[out["RIDAGEYR"].notna()]
    return out, notes


def calibration_slope(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Slope and intercept of a logistic regression of the outcome on logit(prediction); ideal is slope 1, intercept 0."""
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    fit = LogisticRegression(C=1e6, max_iter=1000).fit(z, y)
    return float(fit.coef_[0][0]), float(fit.intercept_[0])


def run_external(path: Path, boot: int, quick: bool) -> dict:
    raw = pd.read_csv(path)
    frame, notes = brfss_frame(raw)
    if quick:
        frame = frame.sample(n=min(len(frame), 20000), random_state=SEED)
    labels = [t for t in TARGETS if t in frame]
    if not labels:
        raise SystemExit("none of the three labels could be built from this file")
    df = nhanes.build_dataset(RAW)
    train = df[df["CYCLE"] != nhanes.TEST_CYCLE].reset_index(drop=True)
    test = df[df["CYCLE"] == nhanes.TEST_CYCLE].reset_index(drop=True)
    params = best_params()
    reduced = IndependentModel(xgb_factory(params), "strict", columns_override={t: SHARED_INPUTS for t in TARGETS})
    reduced.fit(train, train[list(TARGETS)].astype(int))
    p_nhanes = reduced.predict_proba(test)
    p_brfss = reduced.predict_proba(frame)
    x = frame[SHARED_INPUTS]
    rng = np.random.default_rng(SEED)
    result: dict = {"file": path.name, "rows_used": len(frame), "notes": notes, "shared_inputs": SHARED_INPUTS,
                    "bootstrap_replicates": boot, "labels": {}}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for t in labels:
        y = frame[t].to_numpy().astype(int)
        p = p_brfss[t].to_numpy()
        boots = []
        for _ in range(boot):
            d = rng.integers(0, len(y), len(y))
            boots.append(roc_auc_score(y[d], p[d]))
        slope, intercept = calibration_slope(y, p)
        internal = cross_val_predict(xgb_factory(params)(), x, y, cv=cv, method="predict_proba")[:, 1]
        row = {"n": len(y), "prevalence_brfss": float(y.mean()), "mean_predicted_brfss": float(p.mean()),
               "auroc_nhanes_2017_18_same_inputs": float(roc_auc_score(test[t].astype(int), p_nhanes[t])),
               "auroc_brfss_transported": float(roc_auc_score(y, p)), "auroc_brfss_ci95": ci95(np.array(boots)),
               "auroc_age_alone_brfss": float(roc_auc_score(y, frame["RIDAGEYR"])),
               "auroc_brfss_trained_inside_brfss_cv": float(roc_auc_score(y, internal)),
               "calibration_slope": slope, "calibration_intercept": intercept}
        if t == "diabetes" and frame["prediabetes"].any():
            keep = ~frame["prediabetes"].to_numpy()
            row["auroc_brfss_transported_excluding_prediabetes"] = float(roc_auc_score(y[keep], p[keep]))
        result["labels"][t] = row
    return result


def print_external(r: dict) -> list[str]:
    head = (f"[B] EXTERNAL CHECK - BRFSS 2015 (Kaggle file {r['file']}), {r['rows_used']:,} adults, reduced model on "
            f"{len(r['shared_inputs'])} shared inputs ({', '.join(r['shared_inputs'])})")
    out = [head, "", *[f"  note: {n}" for n in r["notes"]], ""]
    out.append(f"  {'':12s}{'prev':>6s}{'pred':>7s} |{'NHANES-J':>9s}{'BRFSS transported [95% CI]':>29s}{'age only':>10s}"
               f"{'in-BRFSS CV':>13s} |{'calib slope':>12s}")
    for t, v in r["labels"].items():
        lo, hi = v["auroc_brfss_ci95"]
        transported = f"{v['auroc_brfss_transported']:.3f} [{lo:.3f}, {hi:.3f}]"
        out.append(f"  {LABEL[t]:12s}{v['prevalence_brfss']:6.1%}{v['mean_predicted_brfss']:7.1%} |"
                   f"{v['auroc_nhanes_2017_18_same_inputs']:9.3f}{transported:>29s}{v['auroc_age_alone_brfss']:10.3f}"
                   f"{v['auroc_brfss_trained_inside_brfss_cv']:13.3f} |{v['calibration_slope']:12.2f}")
        if "auroc_brfss_transported_excluding_prediabetes" in v:
            out.append(f"  {'':12s}diabetes with prediabetes rows removed: {v['auroc_brfss_transported_excluding_prediabetes']:.3f}")
    out += ["", "  prev = observed share in BRFSS; pred = mean predicted by the NHANES-trained model;",
            "  NHANES-J = same reduced model on the NHANES 2017-18 test cycle; age only = AUROC of age by itself in BRFSS;",
            "  in-BRFSS CV = 5-fold cross-validated XGBoost on the same five inputs (what they can reach inside BRFSS)."]
    return out


# ------------------------------------------------------------------------------------------------ main
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["weights", "external", "all"], default="all")
    parser.add_argument("--brfss", type=Path, default=None, help="path of the Kaggle BRFSS 2015 CSV (for check B)")
    parser.add_argument("--boot", type=int, default=500)
    parser.add_argument("--quick", action="store_true", help="tiny run to test the code; numbers are not for reporting")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    boot = 20 if args.quick else args.boot
    set_global_seed()
    logging.disable(logging.WARNING)
    ensure_nhanes()
    started = datetime.now(timezone.utc)
    report: dict = {"run_at": started.isoformat(timespec="seconds"), "quick_mode": args.quick,
                    "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                                    "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__}}
    lines = ["=== PASTE FROM HERE ===", f"environment: {report['environment']}"]
    if args.quick:
        lines.append("QUICK MODE: tiny run to test the code. Do NOT report these numbers.")
    if args.only in ("weights", "all"):
        print("running check A (survey weights) ...", flush=True)
        report["weights"] = run_weights(boot)
        lines += ["", *print_weights(report["weights"])]
    if args.only in ("external", "all"):
        if args.brfss is None:
            lines += ["", ("[B] EXTERNAL CHECK skipped: pass --brfss <path to the Kaggle BRFSS 2015 CSV> "
                           "(e.g. diabetes_012_health_indicators_BRFSS2015.csv).")]
        else:
            print("running check B (BRFSS) ...", flush=True)
            report["external"] = run_external(args.brfss, min(boot, 300), args.quick)
            lines += ["", *print_external(report["external"])]
    lines.append("=== PASTE TO HERE ===")
    out = args.out or ROOT / "reports" / f"publication_checks_{started:%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print("\n".join(lines))
    print(f"\n(full details written to {out})")


if __name__ == "__main__":
    main()
