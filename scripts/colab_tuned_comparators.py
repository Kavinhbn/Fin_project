r"""Comparison models tuned with the same budget as XGBoost (paper/PROTOCOL_TUNED_COMPARATORS.md). Google Colab; public NHANES only.

Trains on 2005-2016 and scores 2017-18 (primary) and 2021-23 (secondary). The models are:
- the shipped strict cascade, refitted with the shipped hyper-parameters;
- a properly built logistic regression: missing-value indicators, one-hot ethnicity, cubic splines on continuous inputs, and a tuned
  L2 penalty;
- random forest, LightGBM and CatBoost, each with 20 TPE trials on 3-fold cross-validation of the training cycles (the XGBoost budget).

Nothing is adopted. NEVER use this with the Korean (KNHANES) files.

Colab (CPU, about 2-4 hours for all models; keep the tab open):
    !git clone --depth 1 https://github.com/Kavinhbn/Fin_project
    !python Fin_project/scripts/colab_tuned_comparators.py
    # or in parts: --models lr   then   --models rf,lgbm,cb   (each run writes its own file)
It prints a block between PASTE FROM HERE / PASTE TO HERE and writes reports/tuned_comparators_*.json (a .partial.json is updated after
each model, so a disconnect does not lose finished models). --quick is a tiny code test whose numbers are NOT for reporting. Refuses to
overwrite --out.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _ensure(packages: list[str]) -> None:
    missing = [p for p in packages if importlib.util.find_spec(p) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=False)


_ensure(["optuna", "lightgbm", "catboost"])
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_untouched_cycle as euc

ROOT = euc.ROOT
import numpy as np
import optuna
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from common.config import SEED, TARGETS, set_global_seed
from data_preprocessing import features, nhanes
from data_preprocessing.features import select_features
from models.cascade import CascadeModel, IndependentModel, xgb_factory
from models.evaluate import expected_calibration_error

BINARY = {"SEX_MALE", "SMOKER", "VIGOROUS_ACTIVITY", "FAM_HEART_ATTACK", "FAM_DIABETES"}
CATEGORICAL = {"RIDRETH1"}


def log(msg: str) -> None:
    print(f"[{datetime.now(timezone.utc):%H:%M:%S} UTC] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ model factories
class LRFactory:
    """Logistic regression built properly: missing-value indicators, one-hot ethnicity, cubic splines, tuned L2 penalty."""

    def __init__(self, C: float = 1.0, n_knots: int = 5) -> None:
        self.C, self.n_knots = C, n_knots

    def __call__(self) -> Any:
        cont = lambda X: [c for c in X.columns if c not in BINARY | CATEGORICAL]
        binary = lambda X: [c for c in X.columns if c in BINARY]
        categ = lambda X: [c for c in X.columns if c in CATEGORICAL]
        pre = ColumnTransformer([
            ("continuous", Pipeline([("impute", SimpleImputer(strategy="median")),
                                     ("spline", SplineTransformer(n_knots=self.n_knots, degree=3, knots="quantile")),
                                     ("scale", StandardScaler())]), cont),
            ("binary", SimpleImputer(strategy="most_frequent"), binary),
            ("ethnicity", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                    ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categ),
            ("missing", MissingIndicator(features="missing-only", error_on_new=False), lambda X: list(X.columns)),
        ])
        return make_pipeline(pre, LogisticRegression(C=self.C, max_iter=3000))


def lr_default() -> Any:  # the paper's Group 1
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))


class RFFactory:
    def __init__(self, **p: Any) -> None:
        self.p = p

    def __call__(self) -> Any:
        return make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestClassifier(**self.p, n_jobs=-1, random_state=SEED))


class LGBMFactory:
    def __init__(self, **p: Any) -> None:
        self.p = p

    def __call__(self) -> Any:
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**self.p, random_state=SEED, n_jobs=-1, verbose=-1)


class CBFactory:
    def __init__(self, **p: Any) -> None:
        self.p = p

    def __call__(self) -> Any:
        from catboost import CatBoostClassifier
        return CatBoostClassifier(**self.p, random_seed=SEED, verbose=False, thread_count=-1)


SPACES = {
    "lr": lambda t: LRFactory(C=t.suggest_float("C", 1e-3, 1e2, log=True), n_knots=t.suggest_int("n_knots", 3, 7)),
    "rf": lambda t: RFFactory(n_estimators=t.suggest_int("n_estimators", 100, 400),
                              min_samples_leaf=t.suggest_int("min_samples_leaf", 5, 50),
                              max_features=t.suggest_float("max_features", 0.2, 0.8),
                              max_depth=t.suggest_int("max_depth", 6, 30)),
    "lgbm": lambda t: LGBMFactory(n_estimators=t.suggest_int("n_estimators", 100, 600),
                                  learning_rate=t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                                  num_leaves=t.suggest_int("num_leaves", 8, 128),
                                  min_child_samples=t.suggest_int("min_child_samples", 5, 100),
                                  subsample=t.suggest_float("subsample", 0.5, 1.0), subsample_freq=1,
                                  colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0)),
    "cb": lambda t: CBFactory(iterations=t.suggest_int("iterations", 200, 800), depth=t.suggest_int("depth", 4, 8),
                              learning_rate=t.suggest_float("learning_rate", 0.02, 0.2, log=True),
                              l2_leaf_reg=t.suggest_float("l2_leaf_reg", 1.0, 10.0)),
}
NAMES = {"lr": "logistic regression, tuned", "rf": "random forest, tuned", "lgbm": "LightGBM, tuned", "cb": "CatBoost, tuned"}
CALIBRATE = {"lr": False, "rf": True, "lgbm": True, "cb": True}   # as in the paper: isotonic for the tree models only


def tune(kind: str, train: pd.DataFrame, trials: int) -> tuple[Any, dict[str, Any], float]:
    """20 TPE trials (the XGBoost budget), objective = mean 3-fold AUROC over the three diseases, one shared parameter set."""
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

    def objective(trial: optuna.Trial) -> float:
        factory = SPACES[kind](trial)
        aucs = []
        for t in TARGETS:
            cols = [c for c in select_features(t, "strict") if c in train.columns]
            p = cross_val_predict(factory(), train[cols], train[t].astype(int), cv=cv, method="predict_proba")[:, 1]
            aucs.append(roc_auc_score(train[t].astype(int), p))
        return float(np.mean(aucs))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=trials)
    best = optuna.trial.FixedTrial(study.best_params)
    return SPACES[kind](best), study.best_params, study.best_value


# ------------------------------------------------------------------------------------------------ scoring
def scores(y: pd.DataFrame, P: pd.DataFrame) -> dict[str, Any]:
    per = {t: float(roc_auc_score(y[t], P[t])) for t in TARGETS}
    return {"auroc": per, "macro_auroc": float(np.mean(list(per.values()))),
            "mean_ece": float(np.mean([expected_calibration_error(y[t].to_numpy(), P[t].to_numpy()) for t in TARGETS]))}


def paired(y: pd.DataFrame, A: pd.DataFrame, B: pd.DataFrame, draws: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in [*TARGETS, "macro"]:
        ts = list(TARGETS) if key == "macro" else [key]
        def m(P: pd.DataFrame, idx: np.ndarray | None = None, ts: list[str] = ts) -> float:
            return float(np.mean([roc_auc_score(y[t].to_numpy()[idx] if idx is not None else y[t], (P[t].to_numpy()[idx]
                                                if idx is not None else P[t])) for t in ts]))
        d = [m(A, i) - m(B, i) for i in draws]
        out[key] = {"difference": m(A) - m(B), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    return out


def with_inputs(cols: list[str], fn: Any) -> Any:
    """Fit with a reduced input set (as scripts/evaluate_untouched_cycle.py does), then restore the full set."""
    features.BASE_FEATURES[:] = cols
    try:
        return fn()
    finally:
        features.BASE_FEATURES[:] = euc.FULL


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="lr,rf,lgbm,cb")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--no-l", action="store_true", help="skip the 2021-23 secondary test")
    ap.add_argument("--quick", action="store_true", help="tiny code test; numbers are NOT for reporting")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    kinds = [k.strip() for k in args.models.split(",") if k.strip()]
    started = datetime.now(timezone.utc)
    out = args.out or ROOT / "reports" / f"tuned_comparators_{'-'.join(kinds)}_{started:%Y%m%d_%H%M%S}.json"
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    partial = out.with_suffix(".partial.json")
    logging.disable(logging.WARNING)
    set_global_seed()
    trials, boot = (2, 30) if args.quick else (args.trials, args.boot)

    euc.ensure_files([(c, letter, int(years.split("-")[0])) for letter, years in nhanes.CYCLES.items() for c in nhanes.COMPONENTS], euc.RAW)
    df = euc.build_reference_dataset()
    train, test = df[df["CYCLE"].isin(list("DEFGHI"))].reset_index(drop=True), df[df["CYCLE"] == "J"].reset_index(drop=True)
    lset = None
    if not args.no_l:
        euc.ensure_files([(c, "L", 2021) for c in euc.L_COMPONENTS], euc.RAW_L)
        lset = euc.build_l_dataset(euc.RAW_L)
    if args.quick:
        train = train.sample(4000, random_state=SEED).reset_index(drop=True)
        test = test.sample(1500, random_state=SEED).reset_index(drop=True)
        lset = lset.sample(1500, random_state=SEED).reset_index(drop=True) if lset is not None else None
    Ytr, Yte = train[list(TARGETS)].astype(int), test[list(TARGETS)].astype(int)
    log(f"train {len(train):,} (2005-2016) | test {len(test):,} (2017-18) | 2021-23: {0 if lset is None else len(lset):,}")
    rng = np.random.default_rng(SEED)
    draws = np.array([rng.integers(0, len(test), len(test)) for _ in range(boot)])
    params = {k: v for k, v in json.loads((ROOT / "reports" / "best_params.json").read_text()).items() if k != "cv_macro_auroc"}

    log("refitting the shipped strict cascade (models/package.py recipe) ...")
    cascade = CascadeModel(xgb_factory(params), "strict").fit(train, Ytr)
    Pc = cascade.predict_proba(test)
    lr0 = IndependentModel(lr_default, "strict", calibrate=False).fit(train, Ytr).predict_proba(test)
    res: dict[str, Any] = {"J": {"cascade": scores(Yte, Pc), "logistic regression, default (paper Group 1)": scores(Yte, lr0)},
                           "J_paired": {"logistic regression, default (paper Group 1)": paired(Yte, Pc, lr0, draws)},
                           "tuned_params": {}, "cv_macro_auroc": {}, "L": {}, "L_paired": {}}
    log(f"cascade macro {res['J']['cascade']['macro_auroc']:.4f} | default logistic {res['J']['logistic regression, default (paper Group 1)']['macro_auroc']:.4f}")

    def save(final: bool) -> None:
        env = f"python {platform.python_version()}, scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}"
        body = {"run_at": started.isoformat(timespec="seconds"), "quick_mode": args.quick, "protocol": "paper/PROTOCOL_TUNED_COMPARATORS.md",
                "environment": env, "trials": trials, "bootstrap_resamples": boot, "models_run": kinds, "complete": final, "results": res}
        (out if final else partial).parent.mkdir(parents=True, exist_ok=True)
        (out if final else partial).write_text(json.dumps(body, indent=1), encoding="utf-8")

    for kind in kinds:
        name = NAMES[kind]
        t0 = time.time()
        try:
            factory, best, cv = tune(kind, train, trials)
            P = IndependentModel(factory, "strict", calibrate=CALIBRATE[kind]).fit(train, Ytr).predict_proba(test)
        except Exception as exc:  # noqa: BLE001  (a library that fails is reported as NOT RUN, never dropped)
            res["J"][name] = f"NOT RUN ({type(exc).__name__}: {exc})"
            log(f"{name}: NOT RUN ({exc})")
            save(False)
            continue
        res["tuned_params"][name], res["cv_macro_auroc"][name] = best, cv
        res["J"][name] = scores(Yte, P)
        res["J_paired"][name] = paired(Yte, Pc, P, draws)
        pm = res["J_paired"][name]["macro"]
        log(f"{name}: macro {res['J'][name]['macro_auroc']:.4f}, cascade minus it {pm['difference']:+.4f} "
            f"[{pm['ci95'][0]:+.4f}, {pm['ci95'][1]:+.4f}] ({time.time() - t0:.0f}s; best {best})")
        if kind == "lr" and lset is not None:
            Yl = lset[list(TARGETS)].astype(int)
            rng_l = np.random.default_rng(SEED)
            draws_l = np.array([rng_l.integers(0, len(lset), len(lset)) for _ in range(boot)])
            cas_v1 = with_inputs(euc.V1, lambda: CascadeModel(xgb_factory(params), "strict").fit(train, Ytr)).predict_proba(lset)
            lr_v1 = with_inputs(euc.V1, lambda f=factory: IndependentModel(f, "strict", calibrate=False).fit(train, Ytr)).predict_proba(lset)
            lr0_v1 = with_inputs(euc.V1, lambda: IndependentModel(lr_default, "strict", calibrate=False).fit(train, Ytr)).predict_proba(lset)
            res["L"] = {"cascade V1": scores(Yl, cas_v1), "logistic regression V1, tuned": scores(Yl, lr_v1),
                        "logistic regression V1, default": scores(Yl, lr0_v1)}
            res["L_paired"] = {"logistic regression V1, tuned": paired(Yl, cas_v1, lr_v1, draws_l),
                               "logistic regression V1, default": paired(Yl, cas_v1, lr0_v1, draws_l)}
            pl = res["L_paired"]["logistic regression V1, tuned"]["macro"]
            log(f"2021-23: cascade V1 minus tuned logistic V1 {pl['difference']:+.4f} [{pl['ci95'][0]:+.4f}, {pl['ci95'][1]:+.4f}]")
        save(False)

    lrp = res["J_paired"].get(NAMES["lr"], {}).get("macro")
    res["statements"] = {
        "1_J_cascade_beats_tuned_logistic": None if lrp is None else bool(lrp["ci95"][0] > 0),
        "2_L_cascade_beats_tuned_logistic": (None if not res["L_paired"] else
                                             bool(res["L_paired"]["logistic regression V1, tuned"]["macro"]["ci95"][0] > 0)),
    }
    lines = ["=== PASTE FROM HERE ===", f"tuned comparators | {'QUICK: NOT REPORTABLE | ' if args.quick else ''}trials {trials} | boot {boot}",
             "| Model (2017-18) | Diabetes | Hypertension | CVD | Macro | Cascade minus it, macro [95% CI] |", "|---|---|---|---|---|---|"]
    for name, r in res["J"].items():
        if not isinstance(r, dict):
            lines.append(f"| {name} | {r} | | | | |")
            continue
        pr = res["J_paired"].get(name, {}).get("macro")
        diff = "-" if pr is None else f"{pr['difference']:+.4f} [{pr['ci95'][0]:+.4f}, {pr['ci95'][1]:+.4f}]"
        lines.append(f"| {name} | " + " | ".join(f"{r['auroc'][t]:.3f}" for t in TARGETS) + f" | {r['macro_auroc']:.4f} | {diff} |")
    for name, pr in res["L_paired"].items():
        lines.append(f"2021-23 cascade V1 minus {name}: {pr['macro']['difference']:+.4f} [{pr['macro']['ci95'][0]:+.4f}, {pr['macro']['ci95'][1]:+.4f}]")
    lines += [f"statements: {res['statements']}", "=== PASTE TO HERE ==="]
    print("\n".join(lines))
    save(True)
    log(f"written {out}" + ("  (QUICK: not reportable)" if args.quick else ""))


if __name__ == "__main__":
    main()
