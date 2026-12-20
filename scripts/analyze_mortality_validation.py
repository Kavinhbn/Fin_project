r"""Does the model's predicted risk mean something real? Check it against death records.

The model is trained to recognise CURRENT diabetes, high blood pressure and heart disease. A fair question is whether its risk numbers
also carry information about what happens to people afterwards. NHANES participants are linked to the National Death Index; CDC
publishes de-identified follow-up files (deaths through 31 December 2019). This script asks, for adults in cycles D-I (examined
2005-2016, up to about 14 years of follow-up):

  * Do the three predicted risks separate people who later die from those who do not, BEYOND age and sex?
    (Harrell's C-index of cross-validated Cox models; differences with paired bootstrap intervals)
  * Do they also beat a simple clinical-style baseline (age, sex, BMI, smoking)?
  * Among adults of the SAME age band, how much higher is the death rate in the top third of predicted risk than in the bottom third?
  * Outcomes: death from any cause, and death from heart disease or stroke (other deaths counted as censored).

Design: the predicted risks are leave-one-cycle-out predictions (each cycle scored by models trained on the other five), so no adult is
scored by a model that saw their cycle. The Cox models are cross-validated too (5 folds). Cycles J and L are never read. Nothing is
tuned. Limits stated up front: associations, not causes; no survey weights; the files are CDC's public-use version, which may differ
slightly from the restricted files; follow-up of the last cycles is short; age explains most of mortality, so the question is the
added value over age.

Needs:  pip install lifelines   (Colab does not have it by default)
Colab:  !pip -q install lifelines
        !git clone --depth 1 https://github.com/Kavinhbn/Fin_project && python Fin_project/scripts/analyze_mortality_validation.py
Prints a block between PASTE FROM HERE / PASTE TO HERE and writes a JSON file. Refuses to overwrite --out.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import platform
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_URL = "https://github.com/Kavinhbn/Fin_project"
MORT_URL = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/NHANES_{years}_MORT_2019_PUBLIC.dat"
# Column positions from CDC's own read-in program (SAS_ReadInProgramAllSurveys.sas, NHANES version), converted to 0-based slices.
MORT_COLS = [("SEQN", (0, 6)), ("ELIGSTAT", (14, 15)), ("MORTSTAT", (15, 16)), ("UCOD_LEADING", (16, 19)),
             ("DIABETES", (19, 20)), ("HYPERTEN", (20, 21)), ("PERMTH_INT", (42, 45)), ("PERMTH_EXM", (45, 48))]
CVD_DEATH_CODES = ("001", "005")  # 001 diseases of heart, 005 cerebrovascular diseases (CDC leading-cause recode)


def find_or_clone_repo() -> Path:
    here = Path(__file__).resolve().parent
    for cand in (here.parent, Path.cwd(), Path.cwd() / "Fin_project"):
        if (cand / "data_preprocessing" / "nhanes.py").exists():
            return cand
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "Fin_project"], check=True)
    return Path.cwd() / "Fin_project"


ROOT = find_or_clone_repo()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import sklearn
import xgboost
from analyze_base_model import FULL, TRAIN, load_training, loco_predict
from evaluate_untouched_cycle import ci95
from sklearn.model_selection import KFold

from common.config import SEED, TARGETS, set_global_seed
from data_preprocessing import nhanes

RAW_MORT = ROOT / "data" / "raw_mortality"
LABEL = {"diabetes": "Diabetes", "hypertension": "Hypertension", "cvd": "CVD"}
AGE_BANDS = (20, 30, 40, 50, 60, 70, 80, 200)
AGE_BANDS_5Y = (20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 200)


# ------------------------------------------------------------------------------------------------ data
def parse_mortality(text: str) -> pd.DataFrame:
    """Parse one CDC public-use linked mortality file (fixed width) into numbers; '.' and blanks become NaN."""
    rows = []
    for line in text.splitlines():
        if line.strip():
            rows.append({name: line[a:b].strip() for name, (a, b) in MORT_COLS})
    df = pd.DataFrame(rows)
    for col in ("SEQN", "ELIGSTAT", "MORTSTAT", "DIABETES", "HYPERTEN", "PERMTH_INT", "PERMTH_EXM"):
        df[col] = pd.to_numeric(df[col].replace({".": np.nan, "": np.nan}), errors="coerce")
    df["UCOD_LEADING"] = df["UCOD_LEADING"].replace({".": ""}).fillna("")
    return df


def download_mortality(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for letter in TRAIN:
        path = dest / f"NHANES_{nhanes.CYCLES[letter].replace('-', '_')}_MORT_2019_PUBLIC.dat"
        if path.exists() and path.stat().st_size > 0:
            continue
        url = MORT_URL.format(years=nhanes.CYCLES[letter].replace("-", "_"))
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=90) as r:
                    path.write_bytes(r.read())
                break
            except (urllib.error.URLError, TimeoutError, OSError):
                time.sleep(2 * (attempt + 1))
        else:
            raise SystemExit(f"could not download {url}")


def load_mortality() -> pd.DataFrame:
    download_mortality(RAW_MORT)
    frames = []
    for letter in TRAIN:
        path = RAW_MORT / f"NHANES_{nhanes.CYCLES[letter].replace('-', '_')}_MORT_2019_PUBLIC.dat"
        frames.append(parse_mortality(path.read_text(encoding="ascii", errors="replace")))
    return pd.concat(frames, ignore_index=True)


def build_cohort(df: pd.DataFrame, mort: pd.DataFrame) -> pd.DataFrame:
    """Adults of the analysis frame who are eligible for follow-up, with time in months and the two event indicators."""
    out = df.merge(mort, on="SEQN", how="inner")
    out = out[(out["ELIGSTAT"] == 1) & out["MORTSTAT"].notna() & out["PERMTH_EXM"].gt(0)].copy()
    out["T_MONTHS"] = out["PERMTH_EXM"].astype(float)
    out["E_ALL"] = (out["MORTSTAT"] == 1).astype(int)
    out["E_CVD"] = ((out["MORTSTAT"] == 1) & out["UCOD_LEADING"].isin(CVD_DEATH_CODES)).astype(int)
    return out.reset_index(drop=True)


def logit(p: pd.Series | np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def design_frames(cohort: pd.DataFrame, risks: pd.DataFrame) -> dict[str, pd.DataFrame]:
    age = cohort["RIDAGEYR"].astype(float)
    base = pd.DataFrame({"age": age, "age2": age ** 2, "male": cohort["SEX_MALE"].astype(float)})
    risk = pd.DataFrame({f"risk_{t}": logit(risks[t]) for t in TARGETS})
    simple = base.assign(bmi=cohort["BMXBMI"].fillna(cohort["BMXBMI"].median()),
                         smoker=cohort["SMOKER"].fillna(cohort["SMOKER"].median()))
    return {"age + sex": base, "predicted risks only": risk, "age + sex + predicted risks": pd.concat([base, risk], axis=1),
            "age + sex + BMI + smoking": simple}


# ------------------------------------------------------------------------------------------------ statistics
def cv_cox_scores(X: pd.DataFrame, t: np.ndarray, e: np.ndarray, folds: int = 5) -> np.ndarray:
    """Out-of-fold log partial hazards from Cox models fitted on the other folds (columns standardised inside each fold)."""
    from lifelines import CoxPHFitter

    score = np.zeros(len(X))
    for tr, te in KFold(folds, shuffle=True, random_state=SEED).split(X):
        mu, sd = X.iloc[tr].mean(), X.iloc[tr].std().replace(0, 1)
        train = ((X.iloc[tr] - mu) / sd).assign(T=t[tr], E=e[tr])
        cph = CoxPHFitter(penalizer=1e-4).fit(train, duration_col="T", event_col="E")
        score[te] = cph.predict_log_partial_hazard((X.iloc[te] - mu) / sd).to_numpy()
    return score


def cv_boosted_cox_scores(X: pd.DataFrame, t: np.ndarray, e: np.ndarray, folds: int = 5) -> np.ndarray:
    """Out-of-fold log hazards from boosted Cox models (XGBoost survival:cox; shallow, untuned; handles missing values natively)."""
    score = np.zeros(len(X))
    label = np.where(e == 1, t, -t)  # XGBoost convention: a negative time marks a censored person
    for tr, te in KFold(folds, shuffle=True, random_state=SEED).split(X):
        model = xgboost.XGBRegressor(objective="survival:cox", n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8,
                                     colsample_bytree=0.8, min_child_weight=20, tree_method="hist", n_jobs=-1, random_state=SEED)
        model.fit(X.iloc[tr], label[tr])
        score[te] = model.predict(X.iloc[te], output_margin=True)
    return score


def c_index(t: np.ndarray, e: np.ndarray, score: np.ndarray) -> float:
    from lifelines.utils import concordance_index

    return float(concordance_index(t, -score, e))  # lifelines: a larger value must mean longer survival


def hazard_ratios(X: pd.DataFrame, t: np.ndarray, e: np.ndarray) -> dict[str, Any]:
    """Hazard ratio per 1 SD of each predicted risk (logit scale), adjusted for age, age squared and sex (whole cohort)."""
    from lifelines import CoxPHFitter

    z = ((X - X.mean()) / X.std().replace(0, 1)).assign(T=t, E=e)
    cph = CoxPHFitter(penalizer=1e-4).fit(z, duration_col="T", event_col="E")
    s = cph.summary
    return {c: {"hazard_ratio": float(s.loc[c, "exp(coef)"]),
                "ci95": [float(s.loc[c, "exp(coef) lower 95%"]), float(s.loc[c, "exp(coef) upper 95%"])]}
            for c in X.columns if c.startswith("risk_")}


def gradient(age: np.ndarray, score: np.ndarray, t_months: np.ndarray, e: np.ndarray,
             bands: tuple[int, ...] = AGE_BANDS) -> dict[str, Any]:
    """Death rate per 1,000 person-years in the bottom, middle and top third of `score`, with thirds drawn WITHIN each age band."""
    band = pd.cut(pd.Series(age), bands, right=False)
    third = pd.Series(np.nan, index=range(len(age)))
    for b in band.cat.categories:
        m = (band == b).to_numpy()
        if m.sum() < 90:
            continue
        third[m] = pd.qcut(pd.Series(score[m]).rank(method="first"), 3, labels=False).to_numpy()
    out: dict[str, Any] = {}
    for k, name in enumerate(("bottom third", "middle third", "top third")):
        m = (third == k).to_numpy()
        py = float(t_months[m].sum() / 12)
        out[name] = {"adults": int(m.sum()), "deaths": int(e[m].sum()), "person_years": py,
                     "rate_per_1000_py": float(e[m].sum() / py * 1000) if py else float("nan")}
    lo, hi = out["bottom third"], out["top third"]
    if lo["deaths"] and hi["deaths"]:
        rr = hi["rate_per_1000_py"] / lo["rate_per_1000_py"]
        se = math.sqrt(1 / lo["deaths"] + 1 / hi["deaths"])
        out["rate_ratio_top_vs_bottom"] = {"value": rr, "ci95": [rr * math.exp(-1.96 * se), rr * math.exp(1.96 * se)]}
    return out


def hazard_ratios_alone(base: pd.DataFrame, risks: pd.DataFrame, t: np.ndarray, e: np.ndarray) -> dict[str, Any]:
    """Hazard ratio per 1 SD of each predicted risk fitted ON ITS OWN (with age, age squared, sex), so the three correlated risks do not compete."""
    out: dict[str, Any] = {}
    for c in risks.columns:
        out.update(hazard_ratios(pd.concat([base, risks[[c]]], axis=1), t, e))
    return out


def boosted_frames(cohort: pd.DataFrame, risks: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """A 'ceiling' for mortality: a boosted Cox model on ALL 27 inputs, with and without the three predicted risks added."""
    inputs = cohort[FULL].astype(float)
    risk = pd.DataFrame({f"risk_{t}": logit(risks[t]) for t in TARGETS})
    return {"all 27 inputs (boosted Cox)": inputs, "all 27 inputs + predicted risks (boosted Cox)": pd.concat([inputs, risk], axis=1)}


def analyse_outcome(name: str, cohort: pd.DataFrame, frames: dict[str, pd.DataFrame], boosted: dict[str, pd.DataFrame], event: str,
                    boot: int) -> dict[str, Any]:
    t, e = cohort["T_MONTHS"].to_numpy(), cohort[event].to_numpy()
    scores = {m: cv_cox_scores(X, t, e) for m, X in frames.items()}
    scores.update({m: cv_boosted_cox_scores(X, t, e) for m, X in boosted.items()})
    rng = np.random.default_rng(SEED)
    draws = [rng.integers(0, len(t), len(t)) for _ in range(boot)]
    boots = {m: np.array([c_index(t[d], e[d], s[d]) for d in draws]) for m, s in scores.items()}
    res: dict[str, Any] = {"events": int(e.sum()), "models": {}, "differences": {}}
    for m, s in scores.items():
        res["models"][m] = {"c_index": c_index(t, e, s), "ci95": ci95(boots[m])}
    full, ceiling = "all 27 inputs (boosted Cox)", "all 27 inputs + predicted risks (boosted Cox)"
    pairs = [("age + sex + predicted risks", "age + sex"), ("age + sex + predicted risks", "age + sex + BMI + smoking"),
             ("age + sex + predicted risks", full), (ceiling, full)]
    for a, b in pairs:
        lo, hi = ci95(boots[a] - boots[b])
        res["differences"][f"{a} minus {b}"] = {"difference": res["models"][a]["c_index"] - res["models"][b]["c_index"], "ci95": [lo, hi],
                                                 "interval_excludes_zero": bool(lo > 0 or hi < 0)}
    base, risks = frames["age + sex"], frames["predicted risks only"]
    res["hazard_ratios_per_sd"] = hazard_ratios(frames["age + sex + predicted risks"], t, e)
    res["hazard_ratios_per_sd_each_risk_alone"] = hazard_ratios_alone(base, risks, t, e)
    age = cohort["RIDAGEYR"].to_numpy(float)
    res["gradient_within_age_bands"] = gradient(age, scores["predicted risks only"], t, e)
    res["gradient_within_5y_age_bands"] = gradient(age, scores["predicted risks only"], t, e, AGE_BANDS_5Y)
    return res


# ------------------------------------------------------------------------------------------------ report
def show(res: dict[str, Any]) -> list[str]:
    c = res["cohort"]
    head = (f"cohort: {c['adults']:,} adults examined 2005-2016 and eligible for follow-up; median follow-up {c['median_followup_years']:.1f} years; "
            f"{c['deaths_all']:,} deaths ({c['deaths_cvd']:,} from heart disease or stroke)")
    out = [head, ""]
    for name, r in res["outcomes"].items():
        out.append(f"[{name}] ({r['events']:,} events) discrimination, Harrell's C [95% CI] (0.5 = chance, 1 = perfect)")
        out += [f"    {m:46s} {v['c_index']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]" for m, v in r["models"].items()]
        out.append("    does adding the three predicted risks help? (paired 95% CI; * = interval excludes 0)")
        out += [f"    {v['difference']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]{'*' if v['interval_excludes_zero'] else ' '}  {k}"
                for k, v in r["differences"].items()]
        out.append("    hazard ratio per 1 SD of each predicted risk, adjusted for age and sex: all three together | each one alone")
        out += [f"      {LABEL[k.replace('risk_', '')]:13s} {v['hazard_ratio']:.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]"
                f"  |  {r['hazard_ratios_per_sd_each_risk_alone'][k]['hazard_ratio']:.2f} "
                f"[{r['hazard_ratios_per_sd_each_risk_alone'][k]['ci95'][0]:.2f}, {r['hazard_ratios_per_sd_each_risk_alone'][k]['ci95'][1]:.2f}]"
                for k, v in r["hazard_ratios_per_sd"].items()]
        for key, width in (("gradient_within_age_bands", 10), ("gradient_within_5y_age_bands", 5)):
            g = r[key]
            out.append(f"    death rate per 1,000 person-years, thirds of predicted risk drawn within {width}-year age bands:")
            out += [f"      {k:13s} {v['rate_per_1000_py']:7.1f}  ({v['deaths']:,} deaths, {v['adults']:,} adults)" for k, v in g.items()
                    if isinstance(v, dict) and "rate_per_1000_py" in v]
            if "rate_ratio_top_vs_bottom" in g:
                rr = g["rate_ratio_top_vs_bottom"]
                out.append(f"      top third vs bottom third: {rr['value']:.2f}x [{rr['ci95'][0]:.2f}, {rr['ci95'][1]:.2f}]")
        out.append("")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--boot", type=int, default=200)
    parser.add_argument("--quick", action="store_true", help="tiny run to test the code; numbers are not for reporting")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    try:
        import lifelines
    except ImportError:
        raise SystemExit("this script needs the 'lifelines' package: pip install lifelines") from None
    started = datetime.now(timezone.utc)
    out_path = args.out or ROOT / "reports" / f"mortality_validation_{started:%Y%m%d_%H%M%S}.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists; refusing to overwrite (pass a new --out)")
    logging.disable(logging.WARNING)
    set_global_seed()
    shared = {k: v for k, v in json.loads((ROOT / "reports" / "best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    if args.quick:
        shared["n_estimators"] = 30
    df = load_training(args.quick)
    print(f"adults in cycles D-I: {len(df):,}; computing leave-one-cycle-out predictions ...", flush=True)
    pred = loco_predict(df, FULL, {t: dict(shared) for t in TARGETS})
    cohort_all = build_cohort(df.assign(**{f"P_{t}": pred[t] for t in TARGETS}), load_mortality())
    risks = cohort_all[[f"P_{t}" for t in TARGETS]].set_axis(list(TARGETS), axis=1)
    frames = design_frames(cohort_all, risks)
    boosted = boosted_frames(cohort_all, risks)
    boot = 10 if args.quick else args.boot
    res: dict[str, Any] = {
        "cohort": {"adults": len(cohort_all), "deaths_all": int(cohort_all["E_ALL"].sum()), "deaths_cvd": int(cohort_all["E_CVD"].sum()),
                   "median_followup_years": float(cohort_all["T_MONTHS"].median() / 12)},
        "outcomes": {"death from any cause": analyse_outcome("all", cohort_all, frames, boosted, "E_ALL", boot),
                     "death from heart disease or stroke": analyse_outcome("cvd", cohort_all, frames, boosted, "E_CVD", boot)},
    }
    env = (f"python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, "
           f"scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}, lifelines {lifelines.__version__}")
    lines = ["=== PASTE FROM HERE ===", f"mortality validation, cycles D-I only | {env}"]
    if args.quick:
        lines.append("QUICK MODE: tiny run to test the code. Do NOT report these numbers.")
    lines += [*show(res), "=== PASTE TO HERE ==="]
    print("\n".join(lines))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"run_at": started.isoformat(), "quick_mode": args.quick, "bootstrap_resamples": boot, "results": res}, indent=1))
    print(f"\n(full details written to {out_path})")


if __name__ == "__main__":
    main()
