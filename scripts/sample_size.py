r"""Sample-size check (TRIPOD+AI item 10): were the training and test sets large enough? A calculation, no model is fitted on patient data.

Development, binary outcome: Riley et al., BMJ 2020 (doi 10.1136/bmj.m441), three criteria:
  (1) expected shrinkage >= 0.9, (2) apparent vs adjusted Nagelkerke R2 within 0.05, (3) overall risk within +-0.05.
  The anticipated Cox-Snell R2 is derived from the C statistic by the simulation method of Riley, Van Calster & Collins, Stat Med 2020
  (doi 10.1002/sim.8806). The criteria are for regression-type models; boosted trees have many more effective parameters, so meeting them is
  necessary, not sufficient.
Evaluation, binary outcome: Riley et al., Stat Med 2021 (doi 10.1002/sim.9025): precise O/E (95% CI width 0.2), C statistic (width 0.1) and
  calibration slope (width 0.2), assuming a well-calibrated model with the observed C and prevalence.
Inputs per head and observed prevalences and AUROCs are read from the data and reports/metrics.json. Writes reports/sample_size.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import _bootstrap  # noqa: F401  (repo root on sys.path)
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

from common.config import SEED, TARGETS
from data_preprocessing.features import select_features

ROOT = Path(__file__).resolve().parents[1]
SIM_N = 1_000_000


def simulate(prev: float, c: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, LogisticRegression]:
    """Linear predictor N(0,1) in non-events, N(mu,1) in events with mu = sqrt(2)*Phi^-1(C) (Riley, Van Calster & Collins 2020)."""
    y = rng.random(SIM_N) < prev
    lp = rng.normal(0, 1, SIM_N) + y * np.sqrt(2) * norm.ppf(c)
    fit = LogisticRegression(C=1e6, max_iter=1000).fit(lp[:, None], y)
    return y, lp, fit


def cox_snell_r2(prev: float, c: float, rng: np.random.Generator) -> float:
    y, lp, fit = simulate(prev, c, rng)
    p = np.clip(fit.predict_proba(lp[:, None])[:, 1], 1e-12, 1 - 1e-12)
    ll_model = np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    ll_null = SIM_N * (prev * np.log(prev) + (1 - prev) * np.log(1 - prev))
    return float(1 - np.exp(-2 * (ll_model - ll_null) / SIM_N))


def development(params: int, prev: float, r2: float) -> dict:
    max_r2 = 1 - (prev ** prev * (1 - prev) ** (1 - prev)) ** 2
    def n_for(shrink: float) -> float:
        return params / ((shrink - 1) * np.log(1 - r2 / shrink))
    s2 = r2 / (r2 + 0.05 * max_r2)
    n1, n2, n3 = n_for(0.9), n_for(s2), (1.96 / 0.05) ** 2 * prev * (1 - prev)
    need = float(np.ceil(max(n1, n2, n3)))
    return {"parameters": params, "anticipated_cox_snell_r2": r2, "max_r2": max_r2, "n_criterion_1_shrinkage": float(np.ceil(n1)),
            "n_criterion_2_optimism": float(np.ceil(n2)), "n_criterion_3_overall_risk": float(np.ceil(n3)), "n_required": need,
            "events_required": float(np.ceil(need * prev)), "events_per_parameter_required": float(need * prev / params)}


def evaluation(prev: float, c: float, rng: np.random.Generator) -> dict:
    se_oe = np.arcsinh(0.1) / 1.96                     # exp(1.96 se) - exp(-1.96 se) = 0.2 around O/E = 1
    n_oe = (1 - prev) / (prev * se_oe ** 2)
    def se_c(n: float) -> float:
        return float(np.sqrt(c * (1 - c) * (1 + (n / 2 - 1) * (1 - c) / (2 - c) + (n / 2 - 1) * c / (1 + c)) / (n ** 2 * prev * (1 - prev))))
    n_c = brentq(lambda n: se_c(n) - 0.1 / 3.92, 50, 1e8)
    _, lp, fit = simulate(prev, c, rng)
    x = fit.decision_function(lp[:, None])              # calibrated linear predictor: true slope 1, intercept 0
    p = 1 / (1 + np.exp(-x))
    w = p * (1 - p)
    info = np.array([[w.mean(), (w * x).mean()], [(w * x).mean(), (w * x * x).mean()]])
    n_slope = np.linalg.inv(info)[1, 1] / (0.2 / 3.92) ** 2
    need = float(np.ceil(max(n_oe, n_c, n_slope)))
    return {"n_oe": float(np.ceil(n_oe)), "n_c_statistic": float(np.ceil(n_c)), "n_calibration_slope": float(np.ceil(n_slope)),
            "n_required": need, "events_required": float(np.ceil(need * prev))}


def main() -> None:
    rng = np.random.default_rng(SEED)
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
    cascade = metrics["modes"]["strict"]["xgboost_cascade"]["per_label"]
    table1 = json.loads((ROOT / "reports" / "table1.json").read_text(encoding="utf-8"))
    sets = {"Training 2005-2016": "train", "Test 2017-18": "J", "Later set 2021-23": "L"}
    got = {}
    for name in sets:
        n = int(table1[name]["N"].replace(",", ""))
        got[name] = {"n": n, **{d: int(table1[name][f"{lbl}, n (%)"].split(" ")[0].replace(",", ""))
                                for d, lbl in (("diabetes", "Diabetes"), ("hypertension", "Hypertension"), ("cvd", "Cardiovascular disease"))}}
    out: dict = {"method": "Riley et al. BMJ 2020 (development), Riley, Van Calster & Collins Stat Med 2020 (R2 from C), Riley et al. "
                           "Stat Med 2021 (evaluation)", "available": got, "per_disease": {}}
    for d in TARGETS:
        params = len(select_features(d, "strict"))
        prev_tr = got["Training 2005-2016"][d] / got["Training 2005-2016"]["n"]
        prev_te = got["Test 2017-18"][d] / got["Test 2017-18"]["n"]
        c = float(cascade[d]["auroc"])
        r2 = cox_snell_r2(prev_tr, c, rng)
        dev, ev = development(params, prev_tr, r2), evaluation(prev_te, c, rng)
        out["per_disease"][d] = {"auroc_used": c, "prevalence_train": prev_tr, "prevalence_test": prev_te, "development": dev, "evaluation": ev,
                                 "train_n_available": got["Training 2005-2016"]["n"], "train_events_available": got["Training 2005-2016"][d],
                                 "test_n_available": got["Test 2017-18"]["n"], "test_events_available": got["Test 2017-18"][d],
                                 "later_n_available": got["Later set 2021-23"]["n"], "later_events_available": got["Later set 2021-23"][d]}
        print(f"{d}: inputs {params}, C {c:.3f}, R2cs {r2:.3f} | development needs n={dev['n_required']:,.0f} ({dev['events_required']:,.0f} "
              f"events) vs {got['Training 2005-2016']['n']:,} ({got['Training 2005-2016'][d]:,}) | evaluation needs n={ev['n_required']:,.0f} "
              f"({ev['events_required']:,.0f} events; O/E {ev['n_oe']:,.0f}, C {ev['n_c_statistic']:,.0f}, slope {ev['n_calibration_slope']:,.0f}) "
              f"vs 2017-18 {got['Test 2017-18']['n']:,} ({got['Test 2017-18'][d]:,}), 2021-23 {got['Later set 2021-23']['n']:,}", flush=True)
    (ROOT / "reports" / "sample_size.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("written reports/sample_size.json")


if __name__ == "__main__":
    main()
