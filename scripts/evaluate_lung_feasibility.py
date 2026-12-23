r"""Feasibility check for a lung-disease extension: can the inputs the app already collects predict it?

This does NOT change the model, the API or the existing reports. It only builds two lung outcomes from questionnaire
items that are already in the downloaded CDC files, fits models on the training cycles (2005-2016) and scores the
held-out 2017-2018 cycle once.

Outcomes ("ever told by a doctor", self-reported, like the CVD label):
  chronic_lung  emphysema (MCQ160G) OR chronic bronchitis (MCQ160K). Both exist in every cycle. The COPD item (MCQ160O) is
                only asked from 2013-14, so it cannot define a label across the training cycles; it is reported per cycle only.
  asthma        MCQ010. Asked in every cycle.
Rows where the answer cannot be determined (refused / don't know / one of the two items missing without a yes) are dropped
for that outcome, as for the three existing labels.

Decisions made BEFORE looking at the test cycle:
  * Headline inputs = the 31 inputs the app already has (none of them defines a lung label). The label items themselves
    (MCQ010, MCQ035, MCQ160G/K/O/P) are never inputs; a guard below enforces it.
  * One extra input is considered, three-level smoking status (never / former / current). It is adopted for the headline
    only if it improves AUROC in ALL six training cycles (leave-one-cycle-out, training cycles only), the same
    rule used for the three diseases. The test cycle plays no part in that decision.
  * Hyper-parameters are reports/best_params.json, which were tuned for the three existing diseases, NOT for lung.
    Tuning for lung would likely help a little; it is left out so the check stays cheap and honest.

Limits: self-reported labels; creatinine/WBC/haemoglobin partly reflect disease already present, so this measures detection of
current disease, not forecasting; no survey weights (as in the rest of the project); spirometry is not used.

Usage: .venv\Scripts\python scripts\evaluate_lung_feasibility.py [--out reports/lung_feasibility.json] [--boot 1000]
Refuses to overwrite an existing --out.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401  (repo root on sys.path)
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from common.config import SEED, set_global_seed
from data_preprocessing import features, nhanes
from models.cascade import xgb_factory
from models.evaluate import best_f1_threshold, expected_calibration_error
from models.train import lr_factory

# Columns that exist in the already-downloaded files but are not part of the production pipeline.
EXTRA_COLUMNS = {"MCQ": ["MCQ010", "MCQ035", "MCQ160G", "MCQ160K", "MCQ160O"], "SMQ": ["SMQ040"]}
LABEL_ITEMS = frozenset({"MCQ010", "MCQ035", "MCQ160G", "MCQ160K", "MCQ160O", "MCQ160P"})
OUTCOMES = {
    "chronic_lung": "told emphysema (MCQ160G) or chronic bronchitis (MCQ160K)",
    "asthma": "told asthma (MCQ010)",
}
YES, NO = 1, 2


def _label(yes: pd.Series, no: pd.Series) -> pd.Series:
    """1 if yes, 0 if no (and not yes), NaN when undetermined."""
    out = pd.Series(np.nan, index=yes.index, dtype="float64")
    out[no] = 0.0
    out[yes] = 1.0
    return out


def define_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """The two lung outcomes. chronic_lung is 1 if either item is 'yes', 0 only if BOTH are 'no', else NaN."""
    emphysema, bronchitis, asthma = df["MCQ160G"], df["MCQ160K"], df["MCQ010"]
    return pd.DataFrame({
        "chronic_lung": _label(emphysema.eq(YES) | bronchitis.eq(YES), emphysema.eq(NO) & bronchitis.eq(NO)),
        "asthma": _label(asthma.eq(YES), asthma.eq(NO)),
    }, index=df.index)


def smoking_status(df: pd.DataFrame) -> pd.Series:
    """0 never (<100 cigarettes), 1 former, 2 current (every day or some days); NaN if unknown."""
    now = df["SMQ040"].isin([1, 2])
    former = df["SMQ020"].eq(YES) & df["SMQ040"].eq(3)
    return pd.Series(np.where(now, 2.0, np.where(former, 1.0, np.where(df["SMQ020"].eq(NO), 0.0, np.nan))), index=df.index)


def input_sets(columns: pd.Index) -> dict[str, list[str]]:
    everything = [c for c in features.select_features("cvd", "full") if c in columns]  # the 31 app inputs
    sets = {
        "age + sex": ["RIDAGEYR", "SEX_MALE"],
        "age + sex + ever-smoked": ["RIDAGEYR", "SEX_MALE", "SMOKER"],
        "all current inputs": everything,
        "all current inputs + smoking status": [*everything, "SMOKING_STATUS"],
    }
    banned = LABEL_ITEMS | set(features.NEVER_FEATURES)
    for name, cols in sets.items():
        if banned & set(cols):
            raise AssertionError(f"leakage: input set {name!r} contains {sorted(banned & set(cols))}")
    return sets


MODELS: dict[str, tuple[str, str]] = {  # model name -> (kind, input set)
    "logistic: age + sex": ("lr", "age + sex"),
    "logistic: age + sex + ever-smoked": ("lr", "age + sex + ever-smoked"),
    "logistic: all current inputs": ("lr", "all current inputs"),
    "xgboost: all current inputs": ("xgb", "all current inputs"),
    "xgboost: all current inputs + smoking status": ("xgb", "all current inputs + smoking status"),
}


def _factory(kind: str, params: dict[str, Any]) -> BaseEstimator:
    return xgb_factory(params)() if kind == "xgb" else lr_factory()


def fit_predict(kind: str, cols: list[str], train: pd.DataFrame, y: pd.Series, test: pd.DataFrame,
                params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, BaseEstimator]:
    """Test probabilities and out-of-fold training probabilities. XGBoost is isotonic-calibrated on its out-of-fold
    predictions (as in the project); logistic regression is left as is."""
    est = _factory(kind, params)
    p_test = est.fit(train[cols], y).predict_proba(test[cols])[:, 1]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(clone(est), train[cols], y, cv=cv, method="predict_proba")[:, 1]
    if kind == "xgb":
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof, y)
        p_test, oof = iso.predict(p_test), iso.predict(oof)
    return p_test, oof, est


def leave_one_cycle_out(train: pd.DataFrame, y: pd.Series, sets: dict[str, list[str]], params: dict[str, Any]) -> dict[str, Any]:
    """AUROC of the same XGBoost on each held-out TRAINING cycle, with and without smoking status."""
    arms = {"without": sets["all current inputs"], "with smoking status": sets["all current inputs + smoking status"]}
    per_cycle: dict[str, dict[str, float]] = {k: {} for k in arms}
    for held in sorted(train["CYCLE"].unique()):
        fit, val = train["CYCLE"] != held, train["CYCLE"] == held
        for name, cols in arms.items():
            clf = xgb_factory(params)().fit(train.loc[fit, cols], y[fit])
            per_cycle[name][held] = float(roc_auc_score(y[val], clf.predict_proba(train.loc[val, cols])[:, 1]))
    gain = {c: per_cycle["with smoking status"][c] - per_cycle["without"][c] for c in per_cycle["without"]}
    improved = sum(g > 0 for g in gain.values())
    return {"per_cycle_auroc": per_cycle, "gain_per_cycle": gain, "mean_gain": float(np.mean(list(gain.values()))),
            "cycles_improved": improved, "n_cycles": len(gain), "adopt_smoking_status": improved == len(gain)}


def _ci(values: np.ndarray) -> list[float]:
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def prevalence_tables(df: pd.DataFrame, outcomes: pd.DataFrame) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for name, definition in OUTCOMES.items():
        known = outcomes[name].notna()
        rows[name] = {
            "definition": definition,
            "excluded_undetermined": int((~known).sum()),
            "per_cycle": {c: {"n": int(known[g.index].sum()), "prevalence": float(outcomes.loc[g.index, name].mean())}
                          for c, g in df.groupby("CYCLE")},
        }
    parts = {"emphysema (MCQ160G)": "MCQ160G", "chronic bronchitis (MCQ160K)": "MCQ160K", "COPD (MCQ160O)": "MCQ160O",
             "asthma (MCQ010)": "MCQ010"}
    rows["components_per_cycle"] = {
        label: {c: ({"asked": int(g[col].isin([YES, NO]).sum()), "share_yes": float(g.loc[g[col].isin([YES, NO]), col].eq(YES).mean())}
                    if g[col].isin([YES, NO]).any() else "not asked in this cycle")
                for c, g in df.groupby("CYCLE")}
        for label, col in parts.items()}
    return rows


def evaluate_outcome(name: str, df: pd.DataFrame, outcomes: pd.DataFrame, params: dict[str, Any], boot: int) -> dict[str, Any]:
    keep = outcomes[name].notna()
    data, y_all = df[keep].reset_index(drop=True), outcomes.loc[keep, name].astype(int).reset_index(drop=True)
    is_test = data["CYCLE"] == nhanes.TEST_CYCLE
    train, test = data[~is_test].reset_index(drop=True), data[is_test].reset_index(drop=True)
    ytr, yte = y_all[~is_test].reset_index(drop=True), y_all[is_test].reset_index(drop=True)
    sets = input_sets(data.columns)

    selection = leave_one_cycle_out(train, ytr, sets, params)
    headline = ("xgboost: all current inputs + smoking status" if selection["adopt_smoking_status"]
                else "xgboost: all current inputs")
    print(f"[{name}] train {len(train):,} (prev {ytr.mean():.1%}) | test {len(test):,} (prev {yte.mean():.1%}) | "
          f"smoking status adopted: {selection['adopt_smoking_status']} "
          f"({selection['cycles_improved']}/{selection['n_cycles']} cycles, mean gain {selection['mean_gain']:+.4f})", flush=True)

    probs: dict[str, np.ndarray] = {}
    oofs: dict[str, np.ndarray] = {}
    fitted: dict[str, BaseEstimator] = {}
    for model, (kind, set_name) in MODELS.items():
        probs[model], oofs[model], fitted[model] = fit_predict(kind, sets[set_name], train, ytr, test, params)
        print(f"[{name}]   {model:46s} test AUROC {roc_auc_score(yte, probs[model]):.4f}", flush=True)

    y = yte.to_numpy()
    rng = np.random.default_rng(SEED)
    draws = [rng.integers(0, len(y), len(y)) for _ in range(boot)]
    auc_boot = {m: np.array([roc_auc_score(y[d], p[d]) for d in draws]) for m, p in probs.items()}
    ap_boot = {m: np.array([average_precision_score(y[d], p[d]) for d in draws]) for m, p in probs.items()}

    report: dict[str, Any] = {}
    for m, p in probs.items():
        report[m] = {"auroc": float(roc_auc_score(y, p)), "auroc_ci95": _ci(auc_boot[m]),
                     "auprc": float(average_precision_score(y, p)), "auprc_ci95": _ci(ap_boot[m]),
                     "brier": float(brier_score_loss(y, p)), "ece": expected_calibration_error(y, p),
                     "mean_predicted": float(p.mean()), "observed_prevalence": float(y.mean())}

    paired = {}
    for other in ("logistic: all current inputs", "logistic: age + sex + ever-smoked", "logistic: age + sex"):
        diff = auc_boot[headline] - auc_boot[other]
        paired[f"{headline} minus {other}"] = {
            "auroc_difference": float(roc_auc_score(y, probs[headline]) - roc_auc_score(y, probs[other])),
            "ci95": _ci(diff), "share_of_resamples_not_better": float((diff <= 0).mean())}

    thr = best_f1_threshold(ytr.to_numpy(), oofs[headline])  # chosen on training out-of-fold predictions only
    pred = probs[headline] >= thr
    threshold_metrics = {"threshold": thr, "sensitivity": float(pred[y == 1].mean()), "specificity": float((~pred[y == 0]).mean()),
                         "ppv": float(y[pred].mean()) if pred.any() else None, "share_flagged": float(pred.mean())}

    ever = test["SMOKER"].to_numpy()
    sub: dict[str, Any] = {}
    sub_rng = np.random.default_rng(SEED)
    for label, mask in (("ever smoked", ever == 1), ("never smoked", ever == 0)):
        ys, ps = y[mask], probs[headline][mask]
        if len(set(ys)) < 2:
            continue
        boots = []
        for _ in range(500):
            d = sub_rng.integers(0, len(ys), len(ys))
            boots.append(roc_auc_score(ys[d], ps[d]))
        sub[label] = {"n": int(mask.sum()), "positives": int(ys.sum()), "auroc": float(roc_auc_score(ys, ps)),
                      "auroc_ci95": _ci(np.array(boots))}

    cols = sets[MODELS[headline][1]]
    importance = pd.Series(fitted[headline].feature_importances_, index=cols).sort_values(ascending=False)  # type: ignore[attr-defined]
    return {
        "n_train": len(train), "n_test": len(test), "positives_train": int(ytr.sum()), "positives_test": int(y.sum()),
        "train_prevalence": float(ytr.mean()), "test_prevalence": float(y.mean()),
        "input_selection_training_cycles_only": selection, "headline_model": headline,
        "test_cycle_results": report, "paired_auroc_differences": paired, "headline_at_f1_threshold": threshold_metrics,
        "headline_by_smoking": sub,
        "headline_top_inputs_gain_not_causal": {k: float(v) for k, v in importance.head(10).items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="reports/lung_feasibility.json")
    parser.add_argument("--boot", type=int, default=1000)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists; refusing to overwrite (pass a new --out)")
    logging.disable(logging.WARNING)
    set_global_seed()
    for comp, cols in EXTRA_COLUMNS.items():
        have = nhanes.COMPONENTS.get(comp, ["SEQN"])
        nhanes.COMPONENTS[comp] = have + [c for c in cols if c not in have]
    df = nhanes.build_dataset()
    df["SMOKING_STATUS"] = smoking_status(df)
    outcomes = define_outcomes(df)
    params = {k: v for k, v in json.loads(Path("reports/best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    result: dict[str, Any] = {
        "purpose": "feasibility of a lung-disease extension; no change to the production model",
        "population": f"{len(df):,} US adults, NHANES 2005-2018 (the same rows as the three existing labels)",
        "test_cycle": nhanes.TEST_CYCLE, "resamples": args.boot, "seed": SEED,
        "hyperparameters": "reports/best_params.json (tuned for diabetes/hypertension/CVD, not for lung)",
        "labels_and_prevalence": prevalence_tables(df, outcomes),
        "outcomes": {name: evaluate_outcome(name, df, outcomes, params, args.boot) for name in OUTCOMES},
    }
    out.write_text(json.dumps(result, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
