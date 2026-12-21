r"""Is the model worth acting on? Decision-curve (net benefit) analysis against three simple alternatives, TRAINING cycles D-I only.

Cycles J (2017-18) and L (2021-23) are never read. Leave-one-cycle-out, strict mode: every adult is scored by a model that never saw
that adult's cycle (the design of scripts/analyze_base_model.py), so the pooled predictions are out-of-sample.

Accuracy (AUROC) says how well a model ranks people; it does not say whether using it is better than doing nothing or than a rule a
clinician could apply by hand. Net benefit does (Vickers & Elkin 2006): at a threshold probability pt, a person with predicted risk >= pt
is flagged for follow-up testing, and
    net benefit = TP/N - FP/N x pt/(1-pt)
so a false alarm costs pt/(1-pt) of a true catch. Strategies compared, all on the same rows:
  - flag nobody (net benefit 0) and flag everybody
  - age + sex + BMI only (a logistic regression a clinic could compute by hand)
  - logistic regression on all inputs
  - XGBoost on all inputs (the shipped heads; the cascade's accuracy is equal, see reports/paired_comparison.json)
and the number of follow-up tests avoided per 100 adults compared with testing everybody, at the same sensitivity-equivalent exchange rate.

Decision thresholds are fixed now: 5, 10, 20, 30, 40 and 50 percent. Descriptive; nothing is adopted or changed on the basis of this
analysis. Two populations: ALL adults (net benefit), and adults who do NOT already know they have the disease, the screening population
(diabetes and hypertension only, because the CVD label has no 'told by a doctor' counterpart in the files). In the second a positive is a
case found by measurement alone. The models' probabilities are calibrated to all adults and overstate risk in that group, so net benefit
would be misleading there; instead each strategy flags the top 10, 20, 30 or 40 percent by predicted risk and the table gives the share of
undiagnosed cases caught and the adults flagged per case found.

Colab:  !git clone --depth 1 https://github.com/Kavinhbn/Fin_project && python Fin_project/scripts/analyze_net_benefit.py
It downloads the public CDC files for cycles D-I and prints a block between PASTE FROM HERE / PASTE TO HERE. Refuses to overwrite --out.
"""
from __future__ import annotations

import argparse
import json
import logging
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
from analyze_base_model import (
    FULL,
    LABEL,
    TRAIN,
    head_cols,
    load_training,
    loco_predict,
    use_inputs,
)
from analyze_new_inputs import told_by_doctor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common.config import SEED, TARGETS, set_global_seed

THRESHOLDS = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50)
FLAG_SHARES = (0.10, 0.20, 0.30, 0.40)
ALL = "all adults"
UNDIAGNOSED = "adults who do not already know they have the disease"
SIMPLE = ["RIDAGEYR", "SEX_MALE", "BMXBMI"]
STRATEGIES = ("age + sex + BMI", "logistic, all inputs", "XGBoost, all inputs")


def net_benefit(y: np.ndarray, flagged: np.ndarray, pt: float) -> float:
    """Net benefit of flagging the rows in `flagged` when a false alarm costs pt/(1-pt) of a true catch."""
    n = len(y)
    tp = float(np.sum(flagged & (y == 1)))
    fp = float(np.sum(flagged & (y == 0)))
    return tp / n - fp / n * pt / (1 - pt)


def treat_all(y: np.ndarray, pt: float) -> float:
    return net_benefit(y, np.ones(len(y), dtype=bool), pt)


def tests_avoided_per_100(nb_model: float, nb_all: float, pt: float) -> float:
    """Follow-up tests avoided per 100 adults, against testing everybody, at the same exchange rate (Vickers 2006)."""
    return 100.0 * (nb_model - nb_all) / (pt / (1 - pt))


def logistic_factory():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))


def loco_logistic(df: pd.DataFrame, inputs: list[str] | None) -> pd.DataFrame:
    """Out-of-cycle logistic-regression predictions. `inputs` None = the columns of the shipped strict-mode heads; else exactly these."""
    pred = pd.DataFrame(np.nan, index=df.index, columns=list(TARGETS))
    for held in TRAIN:
        fit, val = df[df["CYCLE"] != held], df[df["CYCLE"] == held]
        for t in TARGETS:
            if inputs is None:
                with use_inputs(FULL):
                    cols = head_cols(df, t)
            else:
                cols = inputs
            model = logistic_factory().fit(fit[cols], fit[t].astype(int))
            pred.loc[val.index, t] = model.predict_proba(val[cols])[:, 1]
    return pred


def curve(y: np.ndarray, preds: dict[str, np.ndarray], draws: list[np.ndarray]) -> dict[str, Any]:
    """Net benefit at every fixed threshold for each strategy, with paired-bootstrap intervals of XGBoost minus each alternative."""
    out: dict[str, Any] = {"n": len(y), "prevalence": float(y.mean()), "thresholds": {}}
    for pt in THRESHOLDS:
        row: dict[str, Any] = {"treat_none": 0.0, "treat_all": treat_all(y, pt)}
        flags = {name: p >= pt for name, p in preds.items()}
        for name, f in flags.items():
            nb = net_benefit(y, f, pt)
            row[name] = {"net_benefit": nb, "share_flagged": float(f.mean()),
                         "tests_avoided_per_100_vs_testing_all": tests_avoided_per_100(nb, row["treat_all"], pt)}
        for other in ("treat_all", *STRATEGIES[:-1]):
            diffs = []
            for d in draws:
                yd = y[d]
                nb_x = net_benefit(yd, flags["XGBoost, all inputs"][d], pt)
                nb_o = treat_all(yd, pt) if other == "treat_all" else net_benefit(yd, flags[other][d], pt)
                diffs.append(nb_x - nb_o)
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            base = row["treat_all"] if other == "treat_all" else row[other]["net_benefit"]
            row.setdefault("xgboost_minus", {})[other] = {"difference": row["XGBoost, all inputs"]["net_benefit"] - base,
                                                          "ci95": [float(lo), float(hi)], "interval_above_zero": bool(lo > 0)}
        out["thresholds"][f"{pt:.2f}"] = row
    return out


def screening_table(y: np.ndarray, preds: dict[str, np.ndarray], draws: list[np.ndarray]) -> dict[str, Any]:
    """Rank-based comparison for the screening population: flag the top q of adults by predicted risk and count the cases caught.

    Net benefit needs probabilities calibrated to the population it is applied to. The models were trained on all adults (diagnosed
    and not), so their probabilities overstate risk among adults who do not already know they are ill; ranking does not depend on that.
    Reports sensitivity (share of the undiagnosed cases flagged) and the number of adults flagged per case found (number needed to
    screen), and the paired-bootstrap difference in sensitivity of XGBoost minus each alternative."""
    n_cases = int(y.sum())
    out: dict[str, Any] = {"n": len(y), "prevalence": float(y.mean()), "cases": n_cases, "top_share": {}}
    for q in FLAG_SHARES:
        flags = {name: p >= np.quantile(p, 1 - q) for name, p in preds.items()}
        row: dict[str, Any] = {}
        for name, f in flags.items():
            caught = int(np.sum(f & (y == 1)))
            row[name] = {"sensitivity": caught / n_cases, "adults_flagged_per_case_found": float(f.sum()) / max(caught, 1)}
        row["random flagging sensitivity"] = q
        for other in STRATEGIES[:-1]:
            diffs = [flags["XGBoost, all inputs"][d][y[d] == 1].mean() - flags[other][d][y[d] == 1].mean() for d in draws]
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            row.setdefault("xgboost_minus", {})[other] = {
                "difference": row["XGBoost, all inputs"]["sensitivity"] - row[other]["sensitivity"],
                "ci95": [float(lo), float(hi)], "interval_above_zero": bool(lo > 0)}
        out["top_share"][f"{q:.2f}"] = row
    return out


def run(df: pd.DataFrame, models: dict[str, pd.DataFrame], boot: int) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    res: dict[str, Any] = {ALL: {}, UNDIAGNOSED: {}}
    known = told_by_doctor(df)
    for t in TARGETS:
        y = df[t].astype(int).to_numpy()
        preds = {name: m[t].to_numpy() for name, m in models.items()}
        draws = [rng.integers(0, len(y), len(y)) for _ in range(boot)]
        res[ALL][t] = curve(y, preds, draws)
        if t in known:
            keep = (~known[t]).to_numpy()
            ys = y[keep]
            sub_draws = [rng.integers(0, len(ys), len(ys)) for _ in range(boot)]
            res[UNDIAGNOSED][t] = screening_table(ys, {k: v[keep] for k, v in preds.items()}, sub_draws)
    return res


def show_screening(by_t: dict[str, Any]) -> list[str]:
    out = []
    for t, c in by_t.items():
        out.append(f"  {LABEL[t]}: {c['cases']:,} undiagnosed cases among {c['n']:,} adults who do not know they are ill ({c['prevalence']:.1%}); "
                   "share of those cases flagged / adults flagged per case found")
        out.append(f"    {'flag top':>9s} " + " ".join(f"{s[:20]:>22s}" for s in STRATEGIES))
        for q, r in c["top_share"].items():
            cells = " ".join(f"{r[s]['sensitivity']:7.1%} / {r[s]['adults_flagged_per_case_found']:6.1f}   " for s in STRATEGIES)
            out.append(f"    {float(q):>9.0%} {cells}")
        for other in STRATEGIES[:-1]:
            wins = [f"{float(q):.0%}" for q, r in c["top_share"].items() if r["xgboost_minus"][other]["interval_above_zero"]]
            out.append(f"    XGBoost catches more undiagnosed cases than {other} (95% interval above zero) when flagging the top: "
                       f"{', '.join(wins) if wins else 'none'}")
    return out


def show(res: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for pop, by_t in res.items():
        out += [f"[{pop}]"]
        if pop == UNDIAGNOSED:
            out += [*show_screening(by_t), ""]
            continue
        for t, c in by_t.items():
            out.append(f"  {LABEL[t]} (n = {c['n']:,}, prevalence {c['prevalence']:.1%}); net benefit per 100 adults, tests avoided per 100 vs testing all")
            out.append(f"    {'threshold':>9s} {'test all':>9s} " + " ".join(f"{s[:20]:>22s}" for s in STRATEGIES))
            for pt, r in c["thresholds"].items():
                cells = " ".join(f"{100 * r[s]['net_benefit']:7.2f} / {r[s]['tests_avoided_per_100_vs_testing_all']:+6.1f}  " for s in STRATEGIES)
                out.append(f"    {pt:>9s} {100 * r['treat_all']:9.2f} {cells}")
            wins = {o: [pt for pt, r in c["thresholds"].items() if r["xgboost_minus"][o]["interval_above_zero"]]
                    for o in ("treat_all", "age + sex + BMI", "logistic, all inputs")}
            for o, pts in wins.items():
                out.append(f"    XGBoost beats {o} (95% interval above zero) at thresholds: {', '.join(pts) if pts else 'none'}")
        out.append("")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--boot", type=int, default=400)
    parser.add_argument("--quick", action="store_true", help="tiny run to test the code; numbers are not for reporting")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    started = datetime.now(timezone.utc)
    out_path = args.out or ROOT / "reports" / f"net_benefit_{started:%Y%m%d_%H%M%S}.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists; refusing to overwrite (pass a new --out)")
    logging.disable(logging.WARNING)
    set_global_seed()
    boot = 20 if args.quick else args.boot
    shared = {k: v for k, v in json.loads((ROOT / "reports" / "best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    if args.quick:
        shared["n_estimators"] = 30
    params = {t: dict(shared) for t in TARGETS}
    df = load_training(args.quick)
    t0 = time.time()
    print(f"adults in cycles D-I: {len(df):,}", flush=True)
    models = {"age + sex + BMI": loco_logistic(df, SIMPLE), "logistic, all inputs": loco_logistic(df, None),
              "XGBoost, all inputs": loco_predict(df, FULL, params)}
    print(f"  models done ({time.time() - t0:.0f}s)", flush=True)
    res = run(df, models, boot)
    env = (f"python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, "
           f"scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}")
    lines = ["=== PASTE FROM HERE ===", f"net-benefit analysis, cycles D-I only | {env}"]
    if args.quick:
        lines.append("QUICK MODE: tiny run to test the code. Do NOT report these numbers.")
    lines += [*show(res), "=== PASTE TO HERE ==="]
    print("\n".join(lines))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"run_at": started.isoformat(timespec="seconds"), "quick_mode": args.quick, "bootstrap_resamples": boot,
                                    "thresholds": list(THRESHOLDS), "results": res}, indent=1))
    print(f"\n(full details written to {out_path})")


if __name__ == "__main__":
    main()
