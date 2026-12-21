r"""Score a REDUCED model once on KNHANES (Korea) 2019, 2020, 2021 and 2024. Plan: paper/PROTOCOL_KNHANES_2019_2024.md (committed before this file).

The models are trained on NHANES cycles D-I (2005-2016) with the 17 inputs that both surveys measure the same way, with the hyper-parameters of
reports/best_params.json. Nothing is tuned, selected or adjusted using KNHANES. NHANES cycle J is scored with the same reduced models as the reference.
It re-uses the frozen scoring functions of scripts/evaluate_untouched_cycle.py, so KNHANES is scored like the NHANES tests.

  --target K   score KNHANES (pooled and per year) and NHANES cycle J.     --target J   dry run: KNHANES files are never read (tests the code).
  --check-data-only   build the KNHANES data and print label-free checks (flow, prevalence, missing share, medians); no models.

DATA GOVERNANCE: the KNHANES files are used under the KDCA terms (analysis only, no disclosure of individual-level data). Run this on the machine that
holds them, not in a cloud notebook; they are read from data/raw_knhanes/ (git-ignored). Only aggregate results are printed and written.
Refuses to overwrite an existing --out. Needs the NHANES files in data/raw (downloaded by scripts/download_nhanes.py).
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_untouched_cycle as euc

ROOT = euc.ROOT
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import brier_score_loss, roc_auc_score

from common.config import SEED, TARGETS, set_global_seed
from data_preprocessing import nhanes
from data_preprocessing.labels import _combine
from models.cascade import IndependentModel
from models.conformal import ConformalSets, covariate_shift_weights
from models.evaluate import expected_calibration_error

RAW_KNHANES = ROOT / "data" / "raw_knhanes"
YEARS = {"K2019": 2019, "K2020": 2020, "K2021": 2021, "K2024": 2024}
POOLED = "K-pooled"
LABEL = euc.LABEL
# Inputs both surveys measure the same way (protocol, "Inputs"); the 10 other production inputs have no KNHANES counterpart.
REDUCED = ["RIDAGEYR", "SEX_MALE", "BMXBMI", "LBXTC", "LBDHDD", "LBXTR", "LBDLDL", "SMOKER", "LBXSCR", "LBXSUA", "LBXSATSI", "LBXSASSI",
           "LBXSBU", "LBXWBCSI", "LBXHGB", "LBXPLTSI", "ACR"]
SIMPLE = ["RIDAGEYR", "SEX_MALE", "BMXBMI"]
LABEL_DEFINING = ["LBXGH", "LBXGLU", "SBP_MEAN", "DBP_MEAN"]
WANTED = ["age", "sex", "HE_BMI", "HE_sbp", "HE_dbp", "HE_glu", "HE_HbA1c", "HE_fst", "HE_chol", "HE_HDL_st2", "HE_TG", "HE_crea", "HE_Uacid",
          "HE_ast", "HE_alt", "HE_BUN", "HE_WBC", "HE_Bplt", "HE_HB", "HE_Ualb", "HE_Ucrea", "BS1_1", "DI1_dg", "DI1_pt", "DE1_dg", "DE1_pt",
          "DI3_dg", "DI5_dg", "DI6_dg", "wt_itvex", "psu", "kstrata"]
FASTING_HOURS = 8.0
COVERAGE_RULE = 0.88            # protocol: claim 2 transfers if re-weighted pooled coverage >= this for each of the three labels
PAIRS = [("cascade", "logistic"), ("cascade", "random forest"), ("cascade", "xgboost independent"), ("cascade", "logistic age+sex+BMI")]
PAIR_MEANING = {("cascade", "logistic"): "claim 1: cascade vs logistic regression",
                ("cascade", "random forest"): "claim 1: cascade vs random forest",
                ("cascade", "xgboost independent"): "cascade vs independent XGBoost (expected ~0)",
                ("cascade", "logistic age+sex+BMI"): "descriptive: cascade vs a regression on age, sex and BMI only"}
assert set(REDUCED) <= set(euc.FULL), "reduced inputs must be production inputs"


def configure_scoring() -> None:
    """Re-use the frozen NHANES scoring code with this protocol's models and comparisons."""
    euc.MODELS.clear()
    euc.MODELS.update({"cascade": (REDUCED, "cascade"), "logistic": (REDUCED, "lr"), "random forest": (REDUCED, "rf"),
                       "xgboost independent": (REDUCED, "xgb")})
    euc.PAIRS[:] = PAIRS
    euc.PAIR_MEANING.clear()
    euc.PAIR_MEANING.update(PAIR_MEANING)


# ------------------------------------------------------------------------------------------------ data
def read_year(raw: Path, year: int) -> pd.DataFrame:
    """The columns this protocol uses from one KNHANES basic file (hnYY_all.sas7bdat). latin1 only avoids a decode error in text columns we never read."""
    path = raw / f"hn{year % 100:02d}_all.sas7bdat"
    if not path.exists():
        raise SystemExit(f"{path} not found; the KNHANES files are not in this repository (see the protocol, 'Data governance')")
    df = pd.read_sas(path, format="sas7bdat", encoding="latin1")
    if absent := [c for c in WANTED if c not in df.columns]:
        raise ValueError(f"{path.name} is missing {absent}")
    return df[WANTED].copy()


def harmonise(d: pd.DataFrame, cycle: str, stratum_offset: int) -> pd.DataFrame:
    """One KNHANES year in the column layout of the NHANES pipeline, with the protocol's labels. Pure function of the raw columns.

    Labels use the NHANES rule (`_combine`): 1 if any criterion is positive, 0 if the self-report is "no" and nothing is positive, else undetermined."""
    fasting = d["HE_fst"].ge(FASTING_HOURS)
    glucose = d["HE_glu"].where(fasting)                      # NHANES measures glucose, triglycerides and LDL only in the fasting sample
    trig = d["HE_TG"].where(fasting)
    ldl = (d["HE_chol"] - d["HE_HDL_st2"] - trig / 5).where(trig.le(400))   # Friedewald, as NHANES defines LBDLDL (TG <= 400)
    out = pd.DataFrame({
        "RIDAGEYR": d["age"], "SEX_MALE": d["sex"].map({1: 1.0, 2: 0.0}), "BMXBMI": d["HE_BMI"],
        "LBXTC": d["HE_chol"], "LBDHDD": d["HE_HDL_st2"], "LBXTR": trig, "LBDLDL": ldl,
        "SMOKER": d["BS1_1"].map({1: 0.0, 2: 1.0, 3: 0.0}),   # 2 = at least 5 packs (100 cigarettes) in life; 9 = don't know -> missing
        "LBXSCR": d["HE_crea"], "LBXSUA": d["HE_Uacid"], "LBXSATSI": d["HE_alt"], "LBXSASSI": d["HE_ast"], "LBXSBU": d["HE_BUN"],
        "LBXWBCSI": d["HE_WBC"], "LBXHGB": d["HE_HB"], "LBXPLTSI": d["HE_Bplt"],
        "ACR": (100 * d["HE_Ualb"] / d["HE_Ucrea"]).replace([np.inf, -np.inf], np.nan),   # mg/L over mg/dL x 100 = mg/g
        "LBXGH": d["HE_HbA1c"], "LBXGLU": glucose, "SBP_MEAN": d["HE_sbp"], "DBP_MEAN": d["HE_dbp"],
        "WTMEC2YR": d["wt_itvex"], "SDMVPSU": d["psu"], "SDMVSTRA": d["kstrata"] + stratum_offset,
    })
    out["diabetes"] = _combine(d["DE1_dg"].eq(1) | d["HE_HbA1c"].ge(6.5) | glucose.ge(126) | d["DE1_pt"].eq(1), d["DE1_dg"].eq(0))
    out["hypertension"] = _combine(d["DI1_dg"].eq(1) | d["DI1_pt"].eq(1) | d["HE_sbp"].ge(140) | d["HE_dbp"].ge(90), d["DI1_dg"].eq(0))
    cvd_cols = ["DI3_dg", "DI5_dg", "DI6_dg"]
    out["cvd"] = _combine(d[cvd_cols].eq(1).any(axis=1), d[cvd_cols].eq(0).all(axis=1))
    out["CYCLE"] = cycle
    out["_adult"] = d["age"].ge(nhanes.MIN_AGE)
    out["_weighted"] = d["wt_itvex"].gt(0)
    return out


def build_knhanes(raw: Path = RAW_KNHANES) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """Adults 20+ with an exam weight and all three labels, all four years, plus the participant flow per year."""
    frames, flow = [], {}
    for k, (cycle, year) in enumerate(YEARS.items()):
        h = harmonise(read_year(raw, year), cycle, 100 * k)        # strata renumbered per year so the pooled design bootstrap never merges two years
        adults = h[h["_adult"]]
        weighted = adults[adults["_weighted"]]
        labelled = weighted.dropna(subset=list(TARGETS))
        flow[cycle] = {"rows": len(h), "adults_20plus": len(adults), "with_exam_weight": len(weighted), "with_all_three_labels": len(labelled)}
        frames.append(labelled.drop(columns=["_adult", "_weighted"]))
    return pd.concat(frames, ignore_index=True), flow


def schema_problems(knh: pd.DataFrame, reference: pd.DataFrame) -> list[str]:
    """Anything that would make the fitted models fail on KNHANES, found before the models are trained."""
    needed = [*REDUCED, *LABEL_DEFINING, *TARGETS, "WTMEC2YR", "SDMVPSU", "SDMVSTRA", "CYCLE"]
    problems = [f"missing column {c}" for c in needed if c not in knh.columns]
    for c in [*REDUCED, *LABEL_DEFINING]:
        if c in knh.columns and c in reference.columns and knh[c].dtype != reference[c].dtype:
            problems.append(f"{c}: dtype {knh[c].dtype} here, {reference[c].dtype} in the training data")
    return problems


def check_data(knh: pd.DataFrame, flow: dict[str, dict[str, int]], reference: pd.DataFrame) -> list[str]:
    """Label-free checks (flow, missing shares, medians) plus label prevalence; no model has been scored."""
    train, j = reference[reference["CYCLE"] != "J"], reference[reference["CYCLE"] == "J"]
    out = ["[data] checks before any model is scored", "", "participant flow per year (rows, adults 20+, with exam weight, with all three labels):"]
    out += [f"  {c}: " + ", ".join(f"{v:,}" for v in f.values()) for c, f in flow.items()]
    out.append(f"pooled analysed adults: {len(knh):,} | NHANES D-I {len(train):,} | J {len(j):,}")
    out.append("label prevalence (unweighted): " + "; ".join(
        f"{c}: " + " ".join(f"{LABEL[t][:4]} {knh.loc[knh['CYCLE'] == c, t].mean():.1%}" for t in TARGETS) for c in YEARS)
        + "; J: " + " ".join(f"{LABEL[t][:4]} {j[t].mean():.1%}" for t in TARGETS))
    rows = {}
    for c in [*REDUCED, *LABEL_DEFINING]:
        iqr = train[c].quantile(0.75) - train[c].quantile(0.25)
        row = {f"miss {k[1:]}": knh.loc[knh["CYCLE"] == k, c].isna().mean() for k in YEARS}
        row.update({"miss D-I": train[c].isna().mean(), "miss J": j[c].isna().mean()})
        row.update({f"med {k[1:]}": knh.loc[knh["CYCLE"] == k, c].median() for k in YEARS})
        row.update({"med D-I": train[c].median(), "med J": j[c].median(),
                    "shift/IQR": (knh[c].median() - train[c].median()) / iqr if iqr else np.nan})
        rows[c] = row
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    out += ["", "share missing and median per input (shift/IQR = pooled KNHANES median minus D-I median, in D-I interquartile ranges)",
            pd.DataFrame(rows).T.round(3).to_string()]
    gone = [c for c in REDUCED if knh[c].isna().all()]
    out += ["", f"inputs entirely missing in KNHANES: {gone}", f"reduced model: {len(REDUCED)} inputs; simple baseline: {SIMPLE}",
            f"schema problems: {schema_problems(knh, reference) or 'none'}"]
    return out


# ------------------------------------------------------------------------------------------------ evaluation
def evaluate_frame(name: str, df: pd.DataFrame, train: pd.DataFrame, ytr: pd.DataFrame, fitted: dict[str, Any], boot: int) -> dict[str, Any]:
    """Same metrics as euc.evaluate_cycle (the frozen code is re-used for every statistic), with this protocol's model names."""
    y = df[list(TARGETS)].astype(int)
    yv = y.to_numpy()
    preds = {m: model.predict_proba(df)[list(TARGETS)] for m, model in fitted.items()}
    rng = np.random.default_rng(SEED)
    draws = [rng.integers(0, len(df), len(df)) for _ in range(boot)]
    w = df["WTMEC2YR"].to_numpy(dtype=float)
    res: dict[str, Any] = {"cycle": name, "n": len(df), "prevalence": {}, "models": {}, "paired": {}, "calibration_cascade": {}}
    for j, t in enumerate(TARGETS):
        res["prevalence"][t] = {"unweighted": float(yv[:, j].mean()), "weighted": float(np.average(yv[:, j], weights=w))}
    res["models"], res["paired"] = euc.score_models(yv, preds, draws)
    keep = euc.complete_exam(df)
    sub_rng = np.random.default_rng(SEED + 1)
    sub_draws = [sub_rng.integers(0, int(keep.sum()), int(keep.sum())) for _ in range(boot)]
    sub_models, sub_paired = euc.score_models(yv[keep], {m: p[keep] for m, p in preds.items()}, sub_draws)
    res["complete_exam_subset"] = {"n": int(keep.sum()), "share_of_adults": float(keep.mean()), "models": sub_models, "paired": sub_paired}
    pv = preds["cascade"].to_numpy()
    for j, t in enumerate(TARGETS):
        res["calibration_cascade"][t] = {"mean_predicted": float(pv[:, j].mean()), "observed": float(yv[:, j].mean()),
                                         "ece": expected_calibration_error(yv[:, j], pv[:, j]),
                                         "brier": float(brier_score_loss(yv[:, j], pv[:, j]))}
    model = fitted["cascade"]
    used = sorted({c for cols in model.columns_.values() for c in cols} & set(train.columns))
    weights, new_weight = covariate_shift_weights(train[used], df[used])
    res["conformal"] = {"plain": ConformalSets(0.1).fit(model.oof_, ytr).evaluate(preds["cascade"], y),
                        "reweighted_to_this_data": ConformalSets(0.1).fit(model.oof_, ytr, weights, new_weight).evaluate(preds["cascade"], y)}
    strata, psu = df["SDMVSTRA"].to_numpy(), df["SDMVPSU"].to_numpy()
    reps = [euc.rao_wu_weights(w, strata, psu, np.random.default_rng(SEED + k)) for k in range(max(boot // 2, 20))]
    survey: dict[str, Any] = {}
    rep_macro: dict[str, np.ndarray] = {}
    for m in ("cascade", "logistic"):
        pm = preds[m].to_numpy()
        rep_macro[m] = np.array([np.mean([roc_auc_score(yv[:, j], pm[:, j], sample_weight=r) for j in range(len(TARGETS))]) for r in reps])
        survey[m] = {"weighted_macro_auroc": float(np.mean([roc_auc_score(yv[:, j], pm[:, j], sample_weight=w) for j in range(len(TARGETS))])),
                     "ci95": euc.ci95(rep_macro[m])}
    survey["cascade minus logistic"] = {"difference": survey["cascade"]["weighted_macro_auroc"] - survey["logistic"]["weighted_macro_auroc"],
                                        "ci95": euc.ci95(rep_macro["cascade"] - rep_macro["logistic"])}
    res["survey_weighted"] = survey
    return res


def verdicts(results: dict[str, Any]) -> dict[str, Any]:
    """The protocol's two decision rules, applied mechanically."""
    pooled = results[POOLED]
    years = [results[k] for k in YEARS if k in results]
    out: dict[str, Any] = {}
    for other in ("logistic", "random forest"):
        key = f"cascade minus {other}"
        per_year = {y["cycle"]: y["paired"][key]["difference"] for y in years}
        lo, hi = pooled["paired"][key]["ci95"]
        out[f"claim 1: cascade vs {other}"] = {
            "pooled_difference": pooled["paired"][key]["difference"], "pooled_ci95": [lo, hi], "per_year_difference": per_year,
            "transfers": bool(lo > 0 and all(v > 0 for v in per_year.values()))}
    cov = pooled["conformal"]["reweighted_to_this_data"]["coverage_per_label"]
    out["claim 2: re-weighted conformal coverage"] = {"pooled_coverage": cov, "rule": f"each label >= {COVERAGE_RULE}",
                                                      "transfers": bool(all(cov[t] >= COVERAGE_RULE for t in TARGETS))}
    return out


def show(res: dict[str, Any]) -> list[str]:
    prevalence = ", ".join(f"{LABEL[t]} {v['unweighted']:.1%} -> {v['weighted']:.1%}" for t, v in res["prevalence"].items())
    out = [f"=== {res['cycle']} (n = {res['n']:,}) ===", f"prevalence, unweighted -> survey-weighted: {prevalence}", "",
           "AUROC [95% CI] (macro = mean of the three):"]
    for m, v in res["models"].items():
        cells = "  ".join(f"{LABEL[t][:4]} {v[t]['auroc']:.3f}" for t in TARGETS)
        out.append(f"  {m:24s} macro {v['macro']['auroc']:.3f} [{v['macro']['ci95'][0]:.3f}, {v['macro']['ci95'][1]:.3f}]   {cells}")
    out += ["", "Paired macro-AUROC differences (95% CI; * = interval excludes 0):"]
    for k, v in res["paired"].items():
        out.append(f"  {v['difference']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]{'*' if v['interval_excludes_zero'] else ' '}  {k}  ({v['meaning']})")
    sub = res["complete_exam_subset"]
    out += ["", f"Sensitivity, complete-exam adults only: n = {sub['n']:,} ({sub['share_of_adults']:.0%} of adults)"]
    for k in ("cascade minus logistic", "cascade minus random forest"):
        v = sub["paired"][k]
        out.append(f"  {v['difference']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]{'*' if v['interval_excludes_zero'] else ' '}  {k}")
    out += ["", "Calibration of the cascade (mean predicted vs observed; ECE; Brier), no recalibration:"]
    out += [f"  {LABEL[t]:13s} {v['mean_predicted']:.3f} vs {v['observed']:.3f}   ECE {v['ece']:.3f}   Brier {v['brier']:.3f}"
            for t, v in res["calibration_cascade"].items()]
    out += ["", "Conformal sets of the cascade, target coverage 0.90 per label:"]
    for key, label in (("plain", "plain NHANES calibration"), ("reweighted_to_this_data", "re-weighted to this data")):
        c = res["conformal"][key]
        out.append(f"  {label:26s} coverage " + ", ".join(f"{LABEL[t][:4]} {c['coverage_per_label'][t]:.3f}" for t in TARGETS) +
                   f" | joint {c['coverage_joint']:.3f} | uncertain " + ", ".join(f"{c['uncertain_rate'][t]:.1%}" for t in TARGETS))
    s = res["survey_weighted"]
    out += ["", "Survey-weighted macro AUROC (exam weight, Rao-Wu CI):"]
    out += [f"  {m:30s} {v['weighted_macro_auroc']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]" for m, v in s.items() if "weighted_macro_auroc" in v]
    d = s["cascade minus logistic"]
    out.append(f"  cascade minus logistic         {d['difference']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]")
    return out


def show_verdicts(v: dict[str, Any]) -> list[str]:
    out = ["=== decision rules of the protocol, applied mechanically ==="]
    for k, r in v.items():
        if "pooled_difference" in r:
            years = ", ".join(f"{y} {d:+.4f}" for y, d in r["per_year_difference"].items())
            out.append(f"  {k}: pooled {r['pooled_difference']:+.4f} [{r['pooled_ci95'][0]:+.4f}, {r['pooled_ci95'][1]:+.4f}]; per year {years} "
                       f"-> {'TRANSFERS' if r['transfers'] else 'NOT SHOWN in the Korean data'}")
        else:
            cov = ", ".join(f"{LABEL[t][:4]} {r['pooled_coverage'][t]:.3f}" for t in TARGETS)
            out.append(f"  {k}: {cov} (rule: {r['rule']}) -> {'TRANSFERS' if r['transfers'] else 'DID NOT CARRY OVER'}")
    return out


# ------------------------------------------------------------------------------------------------ main
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=["K", "J"], default="K", help="J = dry run; KNHANES is not read at all")
    parser.add_argument("--boot", type=int, default=1000, help="bootstrap resamples for the pooled KNHANES result and for J")
    parser.add_argument("--boot-each", type=int, default=300, help="bootstrap resamples for each single KNHANES year")
    parser.add_argument("--quick", action="store_true", help="tiny run to test the code; numbers are not for reporting")
    parser.add_argument("--check-data-only", action="store_true")
    parser.add_argument("--raw-knhanes", type=Path, default=RAW_KNHANES)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    started = datetime.now(timezone.utc)
    out_path = args.out or ROOT / "reports" / f"knhanes_{args.target}_{started:%Y%m%d_%H%M%S}.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists; refusing to overwrite (pass a new --out)")
    boot, boot_each = (20, 20) if args.quick else (args.boot, args.boot_each)
    logging.disable(logging.WARNING)
    set_global_seed()
    configure_scoring()
    euc.ensure_files([(c, letter, int(years.split("-")[0])) for letter, years in nhanes.CYCLES.items() for c in nhanes.COMPONENTS], euc.RAW)
    reference = euc.build_reference_dataset()
    knh, flow = (build_knhanes(args.raw_knhanes) if args.target == "K" else (None, {}))
    train = reference[reference["CYCLE"] != "J"].reset_index(drop=True)
    j = reference[reference["CYCLE"] == "J"].reset_index(drop=True)
    env = (f"python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, "
           f"scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}")
    header = ["=== PASTE FROM HERE ===", f"target: {args.target} | environment: {env}"]
    if args.quick:
        header.append("QUICK MODE: tiny run to test the code. Do NOT report these numbers.")
    if knh is not None and (problems := schema_problems(knh, reference)):
        raise SystemExit(f"KNHANES does not match the training data layout: {problems}")
    if args.check_data_only:
        if knh is None:
            raise SystemExit("--check-data-only needs --target K")
        print("\n".join([*header, *check_data(knh, flow, reference), "=== PASTE TO HERE ==="]))
        return
    params = {k: v for k, v in json.loads((ROOT / "reports" / "best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    ytr = train[list(TARGETS)].astype(int)
    print(f"training the reduced models ({len(REDUCED)} inputs) on cycles {sorted(train['CYCLE'].unique())} ({len(train):,} adults) ...", flush=True)
    fitted = euc.fit_models(train, ytr, params)
    fitted["logistic age+sex+BMI"] = IndependentModel(euc.lr_factory, "strict", calibrate=False,
                                                      columns_override={t: SIMPLE for t in TARGETS}).fit(train, ytr)
    frames: list[tuple[str, pd.DataFrame, int]] = [("J", j, boot)]
    if knh is not None:
        frames = [(POOLED, knh.reset_index(drop=True), boot),
                  *[(c, knh[knh["CYCLE"] == c].reset_index(drop=True), boot_each) for c in YEARS], *frames]
    results = {name: evaluate_frame(name, frame, train, ytr, fitted, b) for name, frame, b in frames}
    decision = verdicts(results) if knh is not None else {}
    notes = [f"reduced model: {len(REDUCED)} of the 27 production inputs; training cycles D-I only; hyper-parameters reports/best_params.json (not re-tuned)",
             "protocol paper/PROTOCOL_KNHANES_2019_2024.md; participant flow: " + "; ".join(
                 f"{c} {f['with_all_three_labels']:,} of {f['adults_20plus']:,} adults" for c, f in flow.items())]
    lines = [*header, *notes, ""]
    for name, _, _ in frames:
        lines += [*show(results[name]), ""]
    if decision:
        lines += [*show_verdicts(decision), ""]
    lines.append("=== PASTE TO HERE ===")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"run_at": started.isoformat(timespec="seconds"), "quick_mode": args.quick, "target": args.target,
                                    "bootstrap_resamples": boot, "bootstrap_resamples_single_year": boot_each, "reduced_inputs": REDUCED,
                                    "participant_flow": flow, "results": results, "decision_rules": decision}, indent=1))
    print("\n".join(lines))
    print(f"\n(aggregate results written to {out_path})")


if __name__ == "__main__":
    main()
