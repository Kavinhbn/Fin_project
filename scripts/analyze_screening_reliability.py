r"""Three reviewer questions about the base model, answered from leave-one-cycle-out predictions on the TRAINING cycles D-I only.

Cycles J (2017-18) and L (2021-23) are never read. Parts 1-3 only measure things. Part 4 compares ways of fixing the coverage gap and
part 5 applies adoption criteria for one of them (the "60+ only" rule) that were written down before it was run.

  1 UNDIAGNOSED: the labels mix people who already know they are ill with people found only by a measurement. How well does the model
    find the people who do NOT know (the real screening use)? AUROC against healthy adults, and what flagging the 20% highest-risk
    adults would catch.
  2 SUBGROUP COVERAGE: conformal sets promise 90% coverage overall. Does it hold inside sex, age, ethnicity and BMI groups? Three
    ways of calibrating are compared: plain, re-weighted to the held-out cycle (as the shipped model does), and one threshold set per
    group ("Mondrian"), which is the fix if a group falls short.
  3 ABSTENTION: what do the three decisions (confident no / uncertain / confident yes) mean in terms of real disease rates, and how
    does acting only on confident adults compare with deciding for everyone?

Models: the shipped cascade (strict mode, hyper-parameters of reports/best_params.json), refit on five cycles for each held-out cycle.

Colab:  !git clone --depth 1 https://github.com/Kavinhbn/Fin_project && python Fin_project/scripts/analyze_screening_reliability.py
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
from datetime import datetime, timezone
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
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import sklearn
import xgboost
from analyze_base_model import RACE, TRAIN, load_training
from evaluate_untouched_cycle import ci95
from sklearn.metrics import roc_auc_score

from common.config import SEED, TARGETS, set_global_seed
from models.cascade import CascadeModel, xgb_factory
from models.conformal import ConformalSets, covariate_shift_weights

ALPHA = 0.1
LABEL = {"diabetes": "Diabetes", "hypertension": "Hypertension", "cvd": "CVD"}
FAMILIES = ["sex", "age", "ethnicity", "BMI"]
MIN_GROUP, MIN_CAL = 300, 30  # smallest group scored; fewest positives AND negatives needed to calibrate a group on its own
FLAG_SHARE = 0.20
# The "60+ only" rule and the criteria for adopting it, written down BEFORE it was run (the idea itself came from reading the first
# age-band table, so it is exploratory: only cycles D-I support it, and cycle L is spent). Applied separately to each disease.
OLDER_AGE = 60
MAX_EXTRA_UNCERTAIN = 0.05  # all adults: at most 5 more points answered "uncertain" than the shipped sets
MAX_GROUP_LOSS = 0.01       # no group may lose more than 1 point of coverage compared with the shipped sets
SHIPPED, BANDED, UNION, OLDER_ONLY = "shipped (re-weighted)", "age-band calibration", "safe union", "age 60+ only"


def wilson(k: float, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(c - h) / d, (c + h) / d]


def group_labels(df: pd.DataFrame) -> dict[str, pd.Series]:
    """The same groups as scripts/analyze_base_model.py; NaN where the grouping variable is missing."""
    return {
        "sex": df["SEX_MALE"].map({0.0: "female", 1.0: "male"}),
        "age": pd.cut(df["RIDAGEYR"], [20, 40, 60, 200], right=False, labels=["20-39", "40-59", "60+"]).astype(object),
        "ethnicity": df["RIDRETH1"].map(RACE),
        "BMI": pd.cut(df["BMXBMI"], [0, 25, 30, 100], right=False, labels=["<25", "25-29.9", "30+"]).astype(object),
    }


def youden_threshold(p: np.ndarray, y: np.ndarray) -> float:
    """Probability cut-off with the largest sensitivity + specificity (chosen on training-fold predictions only)."""
    order = np.argsort(-p)
    ys = y[order]
    tp, fp = np.cumsum(ys), np.cumsum(1 - ys)
    score = tp / max(ys.sum(), 1) - fp / max((1 - ys).sum(), 1)
    return float(p[order][int(np.argmax(score))])


# ------------------------------------------------------------------------------------------------ folds
def run_folds(df: pd.DataFrame, params: dict[str, Any]) -> dict[str, Any]:
    n = len(df)
    out: dict[str, Any] = {
        "P": pd.DataFrame(np.nan, index=df.index, columns=list(TARGETS)),
        "plain": {t: np.zeros((n, 2), bool) for t in TARGETS}, "reweighted": {t: np.zeros((n, 2), bool) for t in TARGETS},
        "mondrian": {f: {t: np.full((n, 2), -1, np.int8) for t in TARGETS} for f in FAMILIES},
        "youden": {t: np.full(n, np.nan) for t in TARGETS},
    }
    t0 = time.time()
    for held in TRAIN:
        fit, val = df[df["CYCLE"] != held], df[df["CYCLE"] == held]
        yfit = fit[list(TARGETS)].astype(int)
        model = CascadeModel(xgb_factory(params), "strict").fit(fit, yfit)
        pv = model.predict_proba(val)
        out["P"].loc[val.index] = pv
        used = sorted({c for cols in model.columns_.values() for c in cols} & set(fit.columns))
        weights, new_weight = covariate_shift_weights(fit[used], val[used])
        for key, cs in (("plain", ConformalSets(ALPHA).fit(model.oof_, yfit)),
                        ("reweighted", ConformalSets(ALPHA).fit(model.oof_, yfit, weights, new_weight))):
            s = cs.sets(pv)
            for t in TARGETS:
                out[key][t][val.index.to_numpy()] = s[t]
        for t in TARGETS:
            out["youden"][t][val.index.to_numpy()] = youden_threshold(model.oof_[t].to_numpy(), yfit[t].to_numpy())
        fit_g, val_g = group_labels(fit), group_labels(val)
        for fam in FAMILIES:
            for level in val_g[fam].dropna().unique():
                m_fit, m_val = (fit_g[fam] == level).to_numpy(), (val_g[fam] == level).to_numpy()
                pos = yfit.loc[m_fit].sum()
                if not ((pos >= MIN_CAL).all() and ((m_fit.sum() - pos) >= MIN_CAL).all()):
                    continue  # too few rows to calibrate this group on its own: it keeps the plain sets in the comparison
                cs = ConformalSets(ALPHA).fit(model.oof_.iloc[m_fit], yfit.iloc[m_fit])
                s = cs.sets(pv.iloc[m_val])
                for t in TARGETS:
                    out["mondrian"][fam][t][val.index.to_numpy()[m_val]] = s[t].astype(np.int8)
        print(f"  held-out cycle {held} done ({time.time() - t0:.0f}s)", flush=True)
    return out


# ------------------------------------------------------------------------------------------------ analyses
def undiagnosed_table(df: pd.DataFrame, P: pd.DataFrame, boot: int) -> dict[str, Any]:
    told = {"diabetes": (df["DIQ010"] == 1) | (df["DIQ050"] == 1) | (df["DIQ070"] == 1),
            "hypertension": (df["BPQ020"] == 1) | (df["BPQ040A"] == 1)}
    rng = np.random.default_rng(SEED)
    res: dict[str, Any] = {}
    for t, known in told.items():
        case = df[t].astype(int).eq(1)
        p = P[t].to_numpy()
        flagged = p >= np.quantile(p, 1 - FLAG_SHARE)
        row: dict[str, Any] = {"cases": int(case.sum()), "undiagnosed_share_of_cases": float((case & ~known).sum() / case.sum()),
                               "flagged_share": FLAG_SHARE}
        for name, group in (("already diagnosed", case & known), ("undiagnosed", case & ~known)):
            mask = (~case | group).to_numpy()
            y = group.to_numpy()[mask].astype(int)
            pm = p[mask]
            draws = [rng.integers(0, len(y), len(y)) for _ in range(boot)]
            aucs = [roc_auc_score(y[d], pm[d]) for d in draws if 0 < y[d].sum() < len(d)]
            row[name] = {"n_cases": int(group.sum()), "auroc_vs_healthy": float(roc_auc_score(y, pm)), "ci95": ci95(np.array(aucs)),
                         "caught_when_flagging_top_20pct": float(flagged[group.to_numpy()].mean()),
                         "share_of_flagged_adults": float(flagged[group.to_numpy()].sum() / flagged.sum())}
        res[t] = row
    return res


def covered_and_uncertain(S: np.ndarray, y: np.ndarray, applied: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return S[np.arange(len(y)), y][applied].astype(float), S[applied].all(axis=1).astype(float)


def coverage_tables(df: pd.DataFrame, run: dict[str, Any]) -> dict[str, Any]:
    groups = group_labels(df)
    res: dict[str, Any] = {}
    for fam in FAMILIES:
        for level in sorted(groups[fam].dropna().unique()):
            m = (groups[fam] == level).to_numpy()
            if m.sum() < MIN_GROUP:
                continue
            row: dict[str, Any] = {"n": int(m.sum())}
            for t in TARGETS:
                y = df[t].astype(int).to_numpy()[m]
                cell: dict[str, Any] = {}
                for key in ("plain", "reweighted"):
                    cov, unc = covered_and_uncertain(run[key][t][m], y, np.ones(len(y), bool))
                    cell[key] = {"coverage": float(cov.mean()), "ci95": wilson(cov.sum(), len(cov)), "uncertain": float(unc.mean())}
                mond = run["mondrian"][fam][t][m]
                applied = (mond[:, 0] >= 0)
                if applied.any():
                    cov, unc = covered_and_uncertain(mond.astype(bool), y, applied)
                    cell["mondrian"] = {"coverage": float(cov.mean()), "ci95": wilson(cov.sum(), len(cov)), "uncertain": float(unc.mean()),
                                        "n_applied": int(applied.sum())}
                row[t] = cell
            res[f"{fam}: {level}"] = row
    return res


def age_calibration_table(df: pd.DataFrame, run: dict[str, Any]) -> dict[str, Any]:
    """Coverage and share 'uncertain' in EVERY group for four rules: the shipped re-weighted sets; one threshold set per age band;
    the 'safe union' (a set is the shipped set OR the age-band set), which only widens a set and so can never cover less than either;
    and the '60+ only' rule (age-band set for adults 60 and over, the shipped set for everyone else)."""
    methods: dict[str, dict[str, np.ndarray]] = {}
    older = (df["RIDAGEYR"] >= OLDER_AGE).to_numpy()
    for t in TARGETS:
        shipped = run["reweighted"][t]
        age = run["mondrian"]["age"][t]
        applied = age[:, 0] >= 0
        banded = np.where(applied[:, None], age.astype(bool), shipped)
        older_only = np.where((applied & older)[:, None], age.astype(bool), shipped)
        methods[t] = {SHIPPED: shipped, BANDED: banded, UNION: shipped | banded, OLDER_ONLY: older_only}
    masks = {"all adults": np.ones(len(df), bool)}
    for fam, labels in group_labels(df).items():
        for level in sorted(labels.dropna().unique()):
            m = (labels == level).to_numpy()
            if m.sum() >= MIN_GROUP:
                masks[f"{fam}: {level}"] = m
    res: dict[str, Any] = {}
    for name, m in masks.items():
        row: dict[str, Any] = {"n": int(m.sum())}
        for t in TARGETS:
            y = df[t].astype(int).to_numpy()[m]
            cell = {}
            for method, sets in methods[t].items():
                cov, unc = covered_and_uncertain(sets[m], y, np.ones(len(y), bool))
                cell[method] = {"coverage": float(cov.mean()), "ci95": wilson(cov.sum(), len(cov)), "uncertain": float(unc.mean())}
            row[t] = cell
        res[name] = row
    return res


def older_only_decision(table: dict[str, Any]) -> dict[str, Any]:
    """Apply the adoption criteria for the '60+ only' rule, per disease. All three must hold: adults 60+ reach 90% coverage, no group
    loses more than MAX_GROUP_LOSS of coverage against the shipped sets, and all adults get at most MAX_EXTRA_UNCERTAIN more
    'uncertain' answers. Passing is evidence from cycles D-I only."""
    res: dict[str, Any] = {}
    for t in TARGETS:
        loss = {name: row[t][SHIPPED]["coverage"] - row[t][OLDER_ONLY]["coverage"] for name, row in table.items()}
        worst = max(loss, key=lambda k: loss[k])
        old = table[f"age: {OLDER_AGE}+"][t]
        everyone = table["all adults"][t]
        extra = everyone[OLDER_ONLY]["uncertain"] - everyone[SHIPPED]["uncertain"]
        checks = {f"adults {OLDER_AGE}+ reach {1 - ALPHA:.0%} coverage": bool(old[OLDER_ONLY]["coverage"] >= 1 - ALPHA),
                  f"no group loses more than {MAX_GROUP_LOSS:.0%} coverage": bool(loss[worst] <= MAX_GROUP_LOSS),
                  f"at most {MAX_EXTRA_UNCERTAIN:.0%} more uncertain answers": bool(extra <= MAX_EXTRA_UNCERTAIN)}
        res[t] = {"coverage_older_shipped": old[SHIPPED]["coverage"], "coverage_older_rule": old[OLDER_ONLY]["coverage"],
                  "uncertain_older_shipped": old[SHIPPED]["uncertain"], "uncertain_older_rule": old[OLDER_ONLY]["uncertain"],
                  "worst_group": worst, "worst_group_loss": float(loss[worst]), "extra_uncertain_all_adults": float(extra),
                  "checks": checks, "adopt": all(checks.values())}
    return res


def abstention_table(df: pd.DataFrame, run: dict[str, Any]) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for t in TARGETS:
        y = df[t].astype(int).to_numpy()
        s = run["reweighted"][t]
        neg, pos = s[:, 0] & ~s[:, 1], s[:, 1] & ~s[:, 0]
        unc, empty = s[:, 0] & s[:, 1], ~s[:, 0] & ~s[:, 1]
        p = run["P"][t].to_numpy()
        decide_pos = p >= run["youden"][t]
        confident = neg | pos

        def sens_spec(pred: np.ndarray, rows: np.ndarray, y: np.ndarray = y) -> dict[str, float]:
            yy, pp = y[rows], pred[rows]
            return {"sensitivity": float(pp[yy == 1].mean()), "specificity": float((~pp[yy == 0]).mean()), "n": int(rows.sum())}

        res[t] = {
            "buckets": {name: {"share": float(m.mean()), "disease_rate": float(y[m].mean()) if m.any() else float("nan")}
                        for name, m in (("confident no", neg), ("uncertain", unc), ("confident yes", pos), ("neither", empty))},
            "decide_for_everyone": sens_spec(decide_pos, np.ones(len(y), bool)),
            "decide_only_when_confident": sens_spec(pos, confident),
            "overall_prevalence": float(y.mean()),
        }
    return res


# ------------------------------------------------------------------------------------------------ report
def show(res: dict[str, Any]) -> list[str]:
    out = ["[1] Finding people who do NOT yet know they are ill (leave-one-cycle-out predictions; healthy adults as the comparison)"]
    for t, r in res["undiagnosed"].items():
        out.append(f"    {LABEL[t]}: {r['cases']:,} cases, {r['undiagnosed_share_of_cases']:.0%} of them undiagnosed (found only by measurement)")
        for name in ("already diagnosed", "undiagnosed"):
            v = r[name]
            out.append(f"      {name:18s} n={v['n_cases']:5,d}  AUROC {v['auroc_vs_healthy']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]   "
                       f"flagging the top {FLAG_SHARE:.0%} catches {v['caught_when_flagging_top_20pct']:.0%} (chance would be {FLAG_SHARE:.0%})")
    out += ["", "[2] Coverage of the 90% conformal sets inside groups (target 0.90; * = the whole 95% interval is below 0.90)",
            "    columns per disease: plain / re-weighted / one-set-per-group (Mondrian)"]
    for key, row in res["coverage"].items():
        cells = []
        for t in TARGETS:
            c = row[t]
            mark = "*" if c["reweighted"]["ci95"][1] < 0.90 else " "
            mond = f"{c['mondrian']['coverage']:.3f}" if "mondrian" in c else "  n/a"
            cells.append(f"{LABEL[t][:4]} {c['plain']['coverage']:.3f}/{c['reweighted']['coverage']:.3f}{mark}/{mond}")
        out.append(f"    {key:30s} n={row['n']:6,d}  " + "  ".join(cells))
    out += ["", "[3] What the three decisions mean (re-weighted sets; disease rate = share who really have it)"]
    for t, r in res["abstention"].items():
        b = r["buckets"]
        out.append(f"    {LABEL[t]} (overall rate {r['overall_prevalence']:.1%})")
        out.append("      " + " | ".join(f"{k}: {v['share']:.0%} of adults, {v['disease_rate']:.1%} ill" for k, v in b.items() if v["share"] > 0))
        a, c = r["decide_for_everyone"], r["decide_only_when_confident"]
        out.append(f"      decide for everyone     : sensitivity {a['sensitivity']:.1%}, specificity {a['specificity']:.1%}")
        out.append(f"      only when confident     : sensitivity {c['sensitivity']:.1%}, specificity {c['specificity']:.1%} (on {c['n'] / a['n']:.0%} of adults)")
    out += ["", "[4] Fixing the coverage gap: coverage / share 'uncertain' for the shipped sets, one set per age band, the safe union, and",
            f"    the {OLDER_AGE}+ only rule (age-band set for adults {OLDER_AGE}+, shipped set for everyone else)",
            "    (safe union = the shipped set OR the age-band set; * = coverage interval below 0.90)"]
    for t in TARGETS:
        out.append(f"    {LABEL[t]}")
        for name, row in res["age_calibration"].items():
            cells = []
            for method in (SHIPPED, BANDED, UNION, OLDER_ONLY):
                c = row[t][method]
                mark = "*" if c["ci95"][1] < 0.90 else " "
                cells.append(f"{c['coverage']:.3f}{mark}/{c['uncertain']:5.1%}")
            out.append(f"      {name:30s} n={row['n']:6,d}   shipped {cells[0]}   age-band {cells[1]}   union {cells[2]}   "
                       f"{OLDER_AGE}+ only {cells[3]}")
    out += ["", f"[5] Would the {OLDER_AGE}+ only rule be adopted? Criteria fixed in advance, applied to each disease. Evidence is cycles D-I only;",
            "    the rule was suggested by reading the first age-band table, so treat it as exploratory"]
    for t, r in res["older_only_decision"].items():
        out.append(f"    {LABEL[t]}: adults {OLDER_AGE}+ coverage {r['coverage_older_shipped']:.3f} -> {r['coverage_older_rule']:.3f}, "
                   f"uncertain {r['uncertain_older_shipped']:.1%} -> {r['uncertain_older_rule']:.1%}; all adults {r['extra_uncertain_all_adults']:+.1%} uncertain; "
                   f"largest coverage loss {r['worst_group_loss']:+.3f} ({r['worst_group']})")
        out += [f"      [{'pass' if ok else 'FAIL'}] {name}" for name, ok in r["checks"].items()]
        out.append(f"      -> {'ADOPT' if r['adopt'] else 'not adopted'}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--boot", type=int, default=200)
    parser.add_argument("--quick", action="store_true", help="tiny run to test the code; numbers are not for reporting")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    started = datetime.now(timezone.utc)
    out_path = args.out or ROOT / "reports" / f"screening_reliability_{started:%Y%m%d_%H%M%S}.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists; refusing to overwrite (pass a new --out)")
    logging.disable(logging.WARNING)
    set_global_seed()
    params = {k: v for k, v in json.loads((ROOT / "reports" / "best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    if args.quick:
        params["n_estimators"] = 30
    df = load_training(args.quick)
    print(f"adults in cycles D-I: {len(df):,}", flush=True)
    run = run_folds(df, params)
    age_calibration = age_calibration_table(df, run)
    res = {"undiagnosed": undiagnosed_table(df, run["P"], 20 if args.quick else args.boot),
           "coverage": coverage_tables(df, run), "abstention": abstention_table(df, run),
           "age_calibration": age_calibration, "older_only_decision": older_only_decision(age_calibration)}
    env = (f"python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, "
           f"scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}")
    lines = ["=== PASTE FROM HERE ===", f"screening and reliability analysis, cycles D-I only | {env}"]
    if args.quick:
        lines.append("QUICK MODE: tiny run to test the code. Do NOT report these numbers.")
    lines += [*show(res), "=== PASTE TO HERE ==="]
    print("\n".join(lines))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"run_at": started.isoformat(), "quick_mode": args.quick, "results": res}, indent=1))
    print(f"\n(full details written to {out_path})")


if __name__ == "__main__":
    main()
